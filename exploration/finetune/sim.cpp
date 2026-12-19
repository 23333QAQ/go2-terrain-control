// MuJoCo CPU vector simulation for a 50 Hz Go2 residual locomotion policy.
#include <mujoco/mujoco.h>
#include <cmath>
#include <random>
#include <array>
#include <string>
#include <algorithm>
#include <vector>
#include <cstdio>
using namespace std;
const int OBS=80, NACT=12, INFO=10;
const double pi=3.141592653589793;
double sq(double x){return x*x;}
struct Map{
    mjModel* m;
    int ids[4];
    float heights[700][700];
    void build(string path){
        char msg[1024];
        m=mj_loadXML(path.c_str(),nullptr,msg,sizeof(msg));
        if(!m || m->nq!=19 || m->nu!=12){fprintf(stderr,"%s %s\n",path.c_str(),msg);abort();}
        int i=0;
        for(auto name:{"FL","FR","RL","RR"}) ids[i++]=mj_name2id(m,mjOBJ_GEOM,name);
        FILE* f=fopen((path.substr(0,path.size()-4)+".bin").c_str(),"rb");
        if(!f || fread(heights,sizeof(float),700*700,f)!=700*700)abort();
        fclose(f);
    }
    double at(double x,double y)const{
        return heights[clamp(int(50*y),0,699)][clamp(int(50*x),0,699)];
    }
};
static Map maps[9];
struct Sim{
    mjData* d=nullptr; Map* map=nullptr;
    mt19937 rng;
    double cmd, last[12], ret, desired_w, w, heading, travel, ref, steer, lead;
    double vx,vy,wz;
    int next;
    bool test;
    void command(){
        double r=randf();
        cmd = r<.32 ? 0. : r<.78 ? .42 : .42*randf();
        desired_w = r<.32 ? (randf()<.5?-1.:1.)*(.35+.30*randf())
                       : randf()<.46 ? 0. : (randf()-.5)*1.30;
        next=t+int(25+135*randf());
    }
    void prepare(){
        if(t>=next)command();
        w+=clamp(desired_w-w,-.1,.1);
        auto A=d->xmat+9;
        double yaw=atan2(A[3],A[0]);
        double error=clamp(remainder(heading-yaw,2*pi),-.26,.26);
        heading=yaw+error+.02*w;
        steer=clamp(.7*w+1.35*error,-.68,.68);
        lead=.25*w+error;
        ref=yaw+lead;
    }
    int t,id;
    double randf(){return generate_canonical<double,32>(rng);}
    double phase() const {return (t%25)/25.;}
    // Diagonal trot template: 3D foot positions -> analytic per-leg IK.
    void target(double phase,double stride,double turn,double* q){
        for(int i=0;i<4;i++){
            double p=fmod(phase+((i==0||i==3)?0.:.5),1.);
            double u=(p-.58)/.42;
            double u0=(p<.58?.5-p/.58:u-sin(2*pi*u)/(2*pi)-.5);
            double x=(stride-turn*(i%2?-.15:.15))*u0;
            double z=.281-(u>0?.071*sq(sin(pi*u)):0);
            double knee=-acos(clamp((sq(x)+sq(z))/(2*sq(.213))-1.,-.99,.99));
            q[3*i]=(i%2?-1.:1.)*.046+turn*(i<2?.19:-.19)*u0/z;
            q[3*i+1]=atan2(-x,z)-knee*.5;
            q[3*i+2]=knee-.00939;
        }
    }
    void reset(int level,int index,int evaluation){
        test=evaluation;
        if(test)rng.seed(397*index+9031);
        id=test?8:index%8;
        if(map!=maps+id){
            if(d) mj_deleteData(d);
            map=maps+id; d=mj_makeData(map->m);
        }
        mj_resetData(map->m,d);
        t=0;ret=0;travel=0;w=vx=vy=wz=0;next=0;
        auto q=d->qpos;
        q[0]=5.+4*randf();q[1]=5.+4*randf();
        heading=(randf()-.5)*2*pi;
        q[3]=cos(heading*.5);q[6]=sin(heading*.5);
        double highest=0;
        for(double dx:{-.22,0.,.22})for(double dy:{-.16,0.,.16})
            highest=max(highest,map->at(q[0]+dx,q[1]+dy));
        q[2]=.307+highest;
        target(0,0,0,q+7);
        fill(last,last+12,0.);
        mj_forward(map->m,d);
    }
    void contacts(bool* touch,double& crash){
        for(int c=0;c<d->ncon;c++){
            auto& ct=d->contact[c];
            int a=ct.geom[0],b=ct.geom[1];
            if(a<0||b<0)continue;
            if(map->m->geom_bodyid[a]&&map->m->geom_bodyid[b])continue;
            int foot=map->m->geom_bodyid[a]?a:b;
            bool ok=false;
            for(int j=0;j<4;j++)if(foot==map->ids[j]){touch[j]=true;ok=true;}
            if(!ok)crash=1;
        }
    }
    void observe(float* ob){
        auto v=d->qvel;auto q=d->qpos;auto A=d->xmat+9;
        prepare();
        double c=cos(ref),s=sin(ref);
        int n=0;
        ob[n++]=2*(c*v[0]+s*v[1]);ob[n++]=2*(-s*v[0]+c*v[1]);ob[n++]=2*v[2];
        for(int i=3;i<6;i++)ob[n++]=v[i]*.25;
        for(int i=6;i<9;i++)ob[n++]=A[i];
        for(int i=0;i<12;i++)ob[n++]=q[7+i]-(i%3==0?0.:(i%3==1?.85:-1.70));
        for(int i=0;i<12;i++)ob[n++]=v[6+i]*.055;
        for(auto a:last)ob[n++]=a;
        double hit=0;bool touch[4]={};contacts(touch,hit);
        for(auto c:touch)ob[n++]=c;
        ob[n++]=sin(2*pi*phase());ob[n++]=cos(2*pi*phase());
        ob[n++]=cmd*2;ob[n++]=-.4*w;ob[n++]=-sin(lead);ob[n++]=cos(lead);
        for(int i=-1;i<4;i++)for(int j=-2;j<=2;j++)
            ob[n++]=(map->at(q[0]+.18*i*c-.102*j*s,q[1]+.18*i*s+.102*j*c)-q[2]+.29)*6;
        for(int i=0;i<OBS;i++)ob[i]=clamp(ob[i],-5.f,5.f);
    }
    void step(const float* a,float* info){
        auto m=map->m;
        auto v=d->qvel;auto q=d->qpos;
        double prev[12],goal[12],cost=0,rate=0,effort=0,collision=0,slip=0;
        target(phase(),cmd*.29,steer*.29,goal);
        target(fmod(phase()+.96,1.),cmd*.29,steer*.29,prev);
        for(int j=0;j<12;j++)goal[j]+=1.6*(goal[j]-prev[j]);
        for(int j=0;j<12;j++){
            double r=clamp(double(a[j]),-1.,1.);
            rate+=sq(r-last[j]);cost+=sq(r);last[j]=r;
            goal[j]+=r*(j%3==0?.29:.45);
            goal[j]=clamp(goal[j],m->jnt_range[2*(1+j)]+.01,m->jnt_range[2*(1+j)+1]-.01);
        }
        for(int sub=0;sub<8;sub++){
            for(int j=0;j<12;j++){
                double tau=100*(goal[j]-q[7+j])-1.4*v[6+j];
                d->ctrl[j]=clamp(tau,m->actuator_ctrlrange[2*j],m->actuator_ctrlrange[2*j+1]);
                effort+=sq(d->ctrl[j])/8;
            }
            mj_step(m,d);
        }
        t++;
        bool touch[4]={};contacts(touch,collision);
        for(int i=0;i<4;i++)if(touch[i]){
            mjtNum vel[6];mj_objectVelocity(m,d,mjOBJ_GEOM,map->ids[i],vel,0);
            slip+=min(1.,sq(vel[3])+sq(vel[4]));
        }
        auto A=d->xmat+9;
        double ground=0;
        for(double dx:{-.18,.18})for(double dy:{-.14,.14})ground+=map->at(q[0]+dx,q[1]+dy)*.25;
        double height=q[2]-ground;
        double tilt=acos(clamp(A[8],-1.,1.));
        double yaw=atan2(A[3],A[0]);
        double c=cos(yaw),s=sin(yaw);
        double v1=c*v[0]+s*v[1], v2=-s*v[0]+c*v[1];
        vx=.83*vx+.17*v1;vy=.83*vy+.17*v2;wz=.83*wz+.17*v[5];
        travel+=.02*hypot(v1,v2);
        bool fail=A[8]<.70 || height<.14 || !isfinite(q[0]);
        bool done=fail||t>=500;
        bool success=done&&!fail;
        double r=1.38*exp(-sq(vx-cmd)/.045-22*sq(vy))
                 +.82*exp(-sq(wz-w)/.17)
                 +.38*exp(-20*sq(tilt))+.24*exp(-130*sq(height-.286))+.2
                 -.023*(sq(v[3])+sq(v[4]))-.035*sq(v[5]-w)-.12*sq(v[2])
                 -.54*sq(v1-cmd)-.95*sq(v2)-.012*rate-.016*cost-.00010*effort
                 -.20*slip-.6*collision;
        r=clamp(r,-4.,3.)*.05-(fail?3.:0.);
        ret+=r;
        double data[INFO]={r,double(done),double(success),travel,tilt,
            abs(vx-cmd),abs(wz-w),double(fail),double(t),ret};
        copy(data,data+INFO,info);
    }
};
static vector<Sim> envs;
static int threads;
extern "C" void init(const char* dir,int n,int nt,int seed){
    threads=nt;
    string base=string(dir)+"/";
    for(int id=0;id<9;id++)maps[id].build(base+to_string(id)+".xml");
    envs.resize(n);
    for(int i=0;i<n;i++)envs[i].rng.seed(seed+997*i);
}
extern "C" void reset(int start,int n,int level,int eval,float* obs){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++){
        auto& e=envs[start+i];e.reset(level,i,eval);e.observe(obs+i*OBS);
    }
}
extern "C" void advance(int start,int n,int level,int eval,float* actions,float* obs,float* info,double* pose){
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++){
        auto& e=envs[start+i]; e.step(actions+12*i,info+i*INFO);
        if(pose)copy(e.d->qpos,e.d->qpos+19,pose+19*i);
        if(info[i*INFO+1]>0)e.reset(level,i,eval);
        e.observe(obs+OBS*i);
    }
}
