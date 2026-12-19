// Go2 on complete tiled scenes. Policy at 50 Hz, torque control at 400 Hz.
// Model, static vertical ray samples and fixed route lists are shared read-only.
// Each rollout has its own MuJoCo data, random stream and stance reference.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;

constexpr int OBS=106, ACT=13, INFO=16;
constexpr int SIDE=2000, PIXELS=SIDE*SIDE, TRAIN=8, MAX_TICKS=500;
constexpr double PI=3.141592653589793, DT=.02, NOMINAL=.281;
double sq(double x) { return x*x; }
struct Route {
    double x, y, yaw, length;
    int difficulty;
};

struct Map {
    unique_ptr<mjModel, decltype(&mj_deleteModel)> model{nullptr, mj_deleteModel};
    int feet[4], body;
    vector<float> samples;
    vector<Route> routes;
    array<vector<int>,3> pools;

    int cell(double x, double y) const {
        return clamp(int(y*50),0,SIDE-1)*SIDE + clamp(int(x*50),0,SIDE-1);
    }
    double floor_z(double x, double y) const { return samples[cell(x,y)]; }

    void load(const string& base) {
        char message[1024]={};
        model.reset(mj_loadXML((base+".xml").c_str(), nullptr, message, sizeof(message)));
        auto m=model.get();
        if(!m) throw runtime_error(base+".xml: "+message);
        body=mj_name2id(m,mjOBJ_BODY,"base");
        if(body<1 || m->nq!=19 || m->nv!=18 || m->nu!=12 || abs(8*m->opt.timestep-DT)>1e-10)
            throw runtime_error(base+": expected Go2 with 2.5 ms simulation step");
        int k=0;
        for(auto name:{"FL","FR","RL","RR"}) {
            feet[k]=mj_name2id(m,mjOBJ_GEOM,name);
            if(feet[k++]<0) throw runtime_error(base+": missing foot "+name);
        }
        samples.resize(2*PIXELS);
        ifstream binary(base+".bin",ios::binary);
        if(!binary.read(reinterpret_cast<char*>(samples.data()),samples.size()*sizeof(float))
           || binary.peek()!=EOF || !all_of(samples.begin(),samples.end(),[](float x){return isfinite(x);}))
            throw runtime_error(base+".bin: expected two finite 2000 x 2000 float32 layers");
        ifstream source(base+".txt");
        string line;
        while(getline(source,line)) {
            if(line.find_first_not_of(" \t\r")==string::npos || line[0]=='#') continue;
            istringstream row(line);
            Route route{};
            double level;
            if(!(row>>route.x>>route.y>>route.yaw>>route.length>>level) ||
               level!=floor(level) || level<0 || level>2 || route.length<=0 ||
               route.x<0 || route.x>=40 || route.y<0 || route.y>=40)
                throw runtime_error(base+".txt: invalid route "+line);
            route.difficulty=int(level);
            for(int i=route.difficulty;i<3;i++) pools[i].push_back(int(routes.size()));
            routes.push_back(route);
        }
        if(routes.empty()) throw runtime_error(base+".txt: no routes");
    }
};
array<Map,TRAIN+2> maps;

struct Sim {
    unique_ptr<mjData,decltype(&mj_deleteData)> data{nullptr,mj_deleteData};
    const Map* map=nullptr;
    Route route{};
    mt19937 rng;
    int t=0;
    double ca=0, sa=0, cmd=0, w=0, heading=0, steer=0, lead=0;
    double vx=0, vy=0, wz=0, travel=0, ret=0, drop=0, span=0, nearby=0;
    double last[12]={};

    // Diagonal trot and analytic leg IK from the prior locomotion controller.
    void target(double phase, double stride, double turn, double lift, double* q) const {
        for(int i=0;i<4;i++) {
            double p=fmod(phase+((i==0 || i==3)?0.:.5),1.);
            double u=(p-.58)/.42;
            double a=p<.58 ? .5-p/.58 : u-sin(2*PI*u)/(2*PI)-.5;
            double x=(stride-turn*(i%2?-.15:.15))*a;
            double z=NOMINAL-drop-(u>0?lift*sq(sin(PI*u)):0.);
            double knee=-acos(clamp((sq(x)+sq(z))/(2*sq(.213))-1.,-.99,.99));
            q[3*i]=(i%2?-1.:1.)*.046+turn*(i<2?.19:-.19)*a/z;
            q[3*i+1]=atan2(-x,z)-knee*.5;
            q[3*i+2]=knee-.00939;
        }
    }
    double phase() const {return (t%25)/25.;}

    void reset(int level, int index, int evaluation) {
        // Evaluation is independent of train batch size, RNG and curriculum.
        int id=evaluation ? TRAIN+evaluation-1 : index%TRAIN;
        auto next=&maps[id];
        if(next!=map) {
            map=next;
            data.reset(mj_makeData(map->model.get()));
        }
        if(evaluation) route=map->routes[index%map->routes.size()];
        else {
            const auto& pool=map->pools[clamp(level,0,2)];
            int n=pool.empty()?int(map->routes.size()):int(pool.size());
            int i=uniform_int_distribution<int>(0,n-1)(rng);
            route=map->routes[pool.empty()?i:pool[i]];
        }
        auto m=map->model.get();
        auto d=data.get();
        mj_resetData(m,d);
        t=0; w=vx=vy=wz=travel=ret=drop=0;
        fill(last,last+12,0.);
        auto q=d->qpos;
        heading=route.yaw; ca=cos(heading); sa=sin(heading);
        q[0]=route.x; q[1]=route.y;
        q[3]=cos(heading*.5); q[4]=q[5]=0; q[6]=sin(heading*.5);
        double z=map->floor_z(q[0],q[1]);
        for(double x:{-.22,0.,.22}) for(double y:{-.16,0.,.16})
            z=max(z,map->floor_z(q[0]+x*ca-y*sa,q[1]+x*sa+y*ca));
        q[2]=z+.307;
        target(0,0,0,0,q+7);
        mj_forward(m,d);
    }

    void observe(float* ob) {
        auto d=data.get();
        auto q=d->qpos, v=d->qvel, A=d->xmat+9*map->body;
        // Closed-loop line follower with a cross-track correction.
        double yaw=atan2(A[3],A[0]);
        double cross=ca*(q[1]-route.y)-sa*(q[0]-route.x);
        double err=remainder(route.yaw-yaw-atan(1.4*cross),2*PI);
        double desired_w=clamp(2.1*err,-.65,.65);
        cmd=.42*pow(max(0.,cos(err)),3.);
        w+=clamp(desired_w-w,-.1,.1);
        double error=clamp(remainder(heading-yaw,2*PI),-.26,.26);
        heading=yaw+error+DT*w;
        steer=clamp(.7*w+1.35*error,-.68,.68);
        lead=.25*w+error;
        double c=cos(yaw+lead),s=sin(yaw+lead);
        ob[0]=2*(c*v[0]+s*v[1]); ob[1]=2*(-s*v[0]+c*v[1]); ob[2]=2*v[2];
        for(int i=3;i<6;i++) ob[i]=v[i]*.25;
        for(int i=6;i<9;i++) ob[i]=A[i];
        // Express commanded crouching as a change of neutral joint posture.
        double shift=acos(clamp(sq(NOMINAL-drop)/(2*sq(.213))-1.,-.99,.99))
                     -acos(sq(NOMINAL)/(2*sq(.213))-1.);
        for(int i=0;i<12;i++) {
            ob[9+i]=q[7+i]-(i%3==0?0.:(i%3==1?.85+.5*shift:-1.70-shift));
            ob[21+i]=v[6+i]*.055;
            ob[33+i]=last[i];
        }
        fill(ob+45,ob+49,0.f);
        for(int i=0;i<d->ncon;i++) {
            auto& ct=d->contact[i];
            if(ct.geom[0]<0 || ct.geom[1]<0) continue;
            for(int j=0;j<4;j++) if(ct.geom[0]==map->feet[j] || ct.geom[1]==map->feet[j])
                ob[45+j]=1.f;
        }
        ob[49]=sin(2*PI*phase()); ob[50]=cos(2*PI*phase());
        ob[51]=2*cmd; ob[52]=-.4*w; ob[53]=-sin(lead); ob[54]=cos(lead);
        int n=0;
        double lo=1e9,hi=-1e9;
        nearby=0;
        for(int i=-1;i<4;i++) for(int j=-2;j<=2;j++) {
            double y=.102*j;
            double z=map->floor_z(q[0]+.18*i*c-y*s,q[1]+.18*i*s+y*c);
            ob[55+n]=(z-q[2]+.29-drop)*6;
            lo=min(lo,z); hi=max(hi,z);
            // Longer fore-aft coverage for the head, including behind hips.
            double x=.31*i;
            int cell=map->cell(q[0]+x*c-y*s,q[1]+x*s+y*c);
            double gap=map->samples[cell+PIXELS]-map->samples[cell];
            double low=clamp((.40-gap)/.08,0.,1.);
            ob[80+n]=low;
            nearby=max(nearby,low);
            n++;
        }
        span=hi-lo;
        ob[105]=drop/.08;
        for(int i=0;i<OBS;i++) ob[i]=clamp(ob[i],-5.f,5.f);
    }

    void step(const float* a,float* info) {
        auto m=map->model.get();
        auto d=data.get();
        auto v=d->qvel, q=d->qpos;
        // Only the learned action controls body height. Limit its rate.
        double duck=clamp(double(a[12]),0.,1.);
        drop+=clamp(.08*duck-drop,-.125*DT,.125*DT);
        double lift=.071+min({.054,max(0.,span-.006),max(0.,NOMINAL-drop-.20)});
        double goal[12],prev[12],cost=0,rate=0,effort=0;
        target(phase(),cmd*.29,steer*.29,lift,goal);
        target(fmod(phase()+.96,1.),cmd*.29,steer*.29,lift,prev);
        for(int j=0;j<12;j++) {
            double r=clamp(double(a[j]),-1.,1.);
            rate+=sq(r-last[j]); cost+=sq(r); last[j]=r;
            goal[j]+=1.6*(goal[j]-prev[j])+r*(j%3==0?.29:.45);
            goal[j]=clamp(goal[j],m->jnt_range[2*(1+j)]+.01,m->jnt_range[2*(1+j)+1]-.01);
        }
        bool roof=false, impact=false;
        double x0=q[0], y0=q[1], time0=d->time;
        for(int sub=0;sub<8;sub++) {
            for(int j=0;j<12;j++) {
                double tau=100*(goal[j]-q[7+j])-1.4*v[6+j];
                d->ctrl[j]=clamp(tau,m->actuator_ctrlrange[2*j],m->actuator_ctrlrange[2*j+1]);
                effort+=sq(d->ctrl[j])/8.;
            }
            mj_step(m,d);
            for(int i=0;i<d->ncon;i++) {
                int g=d->contact[i].geom[0], h=d->contact[i].geom[1];
                if(g<0 || h<0) continue;
                if(m->geom_bodyid[g]!=0) swap(g,h);
                if(m->geom_bodyid[g]!=0 || m->geom_bodyid[h]==0) continue;
                if(m->geom_group[g]==1 && m->geom_type[g]!=mjGEOM_PLANE) roof=true;
                if(m->geom_bodyid[h]==map->body) impact=true;
            }
        }
        t++;
        double tilt=acos(clamp(1.-2*(sq(q[4])+sq(q[5])),-1.,1.));
        double dx=q[0]-x0,dy=q[1]-y0;
        travel+=hypot(dx,dy);
        double forward=(q[0]-route.x)*ca+(q[1]-route.y)*sa;
        double lateral=(q[1]-route.y)*ca-(q[0]-route.x)*sa;
        double height=q[2]-map->floor_z(q[0],q[1]);
        bool invalid=abs(d->time-time0-DT)>1.e-6 || !isfinite(tilt+forward+lateral+height);
        bool fall=tilt>40.*PI/180. || height<.14 || invalid || (impact&&!roof);
        bool failed=fall || roof || abs(lateral)>.55 || forward<-.4 ||
                    q[0]<.2 || q[1]<.2 || q[0]>39.8 || q[1]>39.8;
        bool success=!failed && forward>=route.length && abs(lateral)<=.30;
        bool done=failed || success || t>=MAX_TICKS;
        double yaw=atan2(2*(q[3]*q[6]+q[4]*q[5]),1.-2*(sq(q[5])+sq(q[6])));
        double c=cos(yaw),s=sin(yaw);
        double fwd=c*v[0]+s*v[1],side=-s*v[0]+c*v[1];
        vx=.83*vx+.17*fwd; vy=.83*vy+.17*side; wz=.83*wz+.17*v[5];
        // Pay for signed displacement along the specified segment. A standing
        // robot receives neither the positive speed reward nor the finish bonus.
        double progress=clamp((dx*ca+dy*sa)/DT,-1.,1.);
        double reward=1.45*progress+1.15*exp(-sq(vx-cmd)/.045-22*sq(vy))
            +.46*exp(-sq(wz-w)/.17)+.32*exp(-15*sq(tilt))-.98
            -.28*sq(duck-nearby)-.3*sq(lateral)-.18*sq(height-.29+drop)
            -.017*(sq(v[3])+sq(v[4]))-.035*sq(v[5]-w)-.10*sq(v[2])
            -.54*sq(fwd-cmd)-.95*sq(side)-.012*rate-.016*cost-.00010*effort;
        reward=.05*clamp(reward,-4.,3.)+(success?6.:(failed?-4.:(done?-2.:0.)));
        ret+=reward;
        double fields[INFO]={reward,double(done),double(success),travel,tilt,
            abs(vx-cmd),abs(wz-w),double(done&&!success),double(t),ret,
            double(roof),double(fall),forward,route.length,double(route.difficulty),drop};
        copy(fields,fields+INFO,info);
    }
};

vector<Sim> envs;
int threads;
} // namespace

extern "C" int init(const char* dir,int n,int nt,int seed) {
    try {
        if(n<1 || nt<1) throw runtime_error("invalid batch or thread count");
        envs.clear();
        string base=string(dir)+"/";
        for(int i=0;i<TRAIN+2;i++) {
            maps[i]=Map{};
            maps[i].load(base+to_string(i));
        }
        threads=nt;
        envs.resize(n);
        for(int i=0;i<n;i++) envs[i].rng.seed(unsigned(seed)+997u*i);
        return 0;
    } catch(const exception& e) {
        fprintf(stderr,"Go2 simulation init failed: %s\n",e.what());
        return -1;
    }
}
// Hold-out evaluation uses just the last slot, regardless of scene number.
extern "C" int init_scene(const char* path,int n,int nt) {
    try {
        if(n<1 || nt<1) throw runtime_error("invalid batch or thread count");
        envs.clear();
        maps[TRAIN+1]=Map{};
        maps[TRAIN+1].load(path);
        if(maps[TRAIN+1].routes.size()!=size_t(n)) throw runtime_error("route count mismatch");
        threads=nt;
        envs.resize(n);
        return 0;
    } catch(const exception& e) {
        fprintf(stderr,"Go2 evaluation init failed: %s\n",e.what());
        return -1;
    }
}
extern "C" void reset(int start,int n,int level,int eval,float* obs) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) {
        auto& e=envs[start+i]; e.reset(level,i,eval); e.observe(obs+i*OBS);
    }
}
extern "C" void get_pose(int start,int n,double* pose) {
    for(int i=0;i<n;i++) {
        auto q=envs[start+i].data->qpos;
        copy(q,q+19,pose+19*i);
    }
}
extern "C" void advance(int start,int n,int level,int eval,float* actions,float* obs,float* info,double* pose) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) {
        auto& e=envs[start+i];
        e.step(actions+ACT*i,info+i*INFO);
        if(pose) {
            auto q=e.data->qpos;
            copy(q,q+19,pose+19*i);
        }
        if(info[i*INFO+1]>0) e.reset(level,i,eval);
        e.observe(obs+OBS*i);
    }
}
