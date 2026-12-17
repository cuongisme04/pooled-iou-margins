// Honour Thesis. Integer enclosures for a shared box of up to eight groups.
// All intervals are closed, including between lattice endpoints.
#include <array>
#include <vector>
#include <queue>
#include <cassert>
#include <algorithm>
#include <cstdint>
using namespace std;
using I=long long;
using Z=__int128_t;
using V=array<I,8>;
constexpr I H=1LL<<24, S=10000000000000LL;
I down(Z p,I q) {
    assert(q>0);
    const Z z=p/q-(p%q<0);
    assert(-Z(500)*S<=z && z<=Z(500)*S);
    return I(z);
}
struct Ratio {I x,y;};
struct Term {
    int n,sg;
    const I *t,*u;
    Ratio at(const V& w) const {
        I x=0,y=0;
        for(int i=0;i<n;i++){x+=w[i]*t[i];y+=w[i]*u[i];}
        return {x,y};
    }
    Ratio edge(const V& l,const V& r,int sign) const {
        auto a=at(l);
        for(int z=0;z<=n+2;z++){
            I p=0,q=0;
            for(int i=0;i<n;i++){
                I w=sign*(Z(t[i])*a.y-Z(u[i])*a.x)<0?r[i]:l[i];
                p+=t[i]*w; q+=u[i]*w;
            }
            Z test=sign*(Z(p)*a.y-Z(q)*a.x);
            if(!test)return {p,q};
            assert(test<0);
            a={p,q};
        }
        __builtin_trap();
    }
    // Lower bound on signed derivative times S. Also valid for the secant
    // slopes when rlo and rhi enclose the ratio at a specified anchor.
    I lower(int i,I rlo,I rhi,I lo,I hi,int sign) const {
        Z p=(Z(S)*t[i]-Z(u[i])*(sign==1?rhi:rlo))*sign;
        return down(p*H,p<0?lo:hi);
    }
};
#ifdef PAIRED
#include "paired.inc"
#endif
struct Box {
    V l,r; I low;
    bool operator<(const Box& b)const{return low>b.low;}
};
struct Run {
    int n;
    vector<Term> terms;
    I best=100*S;
    V witness={};
    I nodes=0;
    void test(const V& v){
        I ub=0;
        for(auto &a:terms){
            auto x=a.at(v);
            ub-=down(-Z(S)*x.x*a.sg,x.y);
        }
        if(ub<best){best=ub;witness=v;}
    }
    void process(Box& box){
        ++nodes;
        V& l=box.l;V& r=box.r;
        V v{},p{},d{};
        for(int pass=0;pass<n;pass++){
            V low{},negative{};
            for(const auto& a:terms){
                const I dl=a.at(l).y,dh=a.at(r).y;
                auto mi=a.edge(l,r,1);auto ma=a.edge(l,r,-1);
                I rlo=down(Z(S)*mi.x,mi.y),rhi=-down(-Z(S)*ma.x,ma.y);
                for(int i=0;i<n;i++)if(l[i]<r[i]){
                    low[i]+=a.lower(i,rlo,rhi,dl,dh,a.sg);
                    negative[i]+=a.lower(i,rlo,rhi,dl,dh,-a.sg);
                }
            }
            int changed=0;
            for(int i=0;i<n;i++)if(l[i]<r[i]){
                if(low[i]>=0){r[i]=l[i];changed++;}
                else if(negative[i]>=0){l[i]=r[i];changed++;}
            }
            if(!changed)break;
        }
        for(int i=0;i<n;i++)v[i]=min(r[i],max(l[i],witness[i]));
        test(v);
        I val=0;
        for(const auto& a:terms){
            auto x=a.at(v);
            val+=down(Z(a.sg)*x.x*S,x.y);
            const I dl=a.at(l).y,dh=a.at(r).y;
            I bot=down(Z(S)*x.x,x.y),top=-down(-Z(S)*x.x,x.y);
            for(int i=0;i<n;i++)if(l[i]<r[i]){
                p[i]+=a.lower(i,bot,top,dl,dh,a.sg);
                d[i]+=a.lower(i,bot,top,dl,dh,-a.sg);
            }
        }
        Z fix=0;
        for(int i=0;i<n;i++)fix+=min(Z(0),min(Z(v[i]-l[i])*d[i],Z(r[i]-v[i])*p[i]));
        box.low=fix < -Z(terms.size())*S*H ? -I(terms.size()/2)*S : val+down(fix,H);
        box.low=max(box.low,-I(terms.size()/2)*S);
#ifdef PAIRED
        if(box.low<best)box.low=max(box.low,paired(terms,l,r,v,val,n));
#endif
    }
};
extern "C" I solve(int n,int k,const I*T,const I*U,I A,I limit,I eps,I *w,I *info){
    assert(n>1 && n<=8 && k>=1 && k<=21 && H<A && A<=5*H && limit>=n);
    Run c;c.n=n;
    for(int a=0;a<2*k;a++){
        Term z{n,(a<k?1:-1),T+a*n,U+a*n};
        I y=0;
        for(int i=0;i<n;i++){
            assert(0<=z.t[i] && z.t[i]<=z.u[i] && z.u[i]<=10000000000LL);
            y+=z.u[i];
        }
        assert(y>0 && y<=10000000000LL);
        c.terms.push_back(z);
    }
    V initial{};
    for(int i=0;i<n;i++){assert(w[i]>=H&&w[i]<=A);initial[i]=w[i];}
    c.test(initial);
    priority_queue<Box> queue;
    for(int i=0;i<n;i++){
        Box b{};b.l.fill(H);b.r.fill(A);b.r[i]=H;
        c.process(b);queue.push(b);
    }
    while(c.nodes+2<=limit){
        auto b=queue.top();
        if(eps==0?(c.best<=0||b.low>0):(c.best-b.low<=eps))break;
        int split=-1;I span=1;
        for(int i=0;i<n;i++)if(b.r[i]-b.l[i]>span){split=i;span=b.r[i]-b.l[i];}
        if(split<0)break;
        queue.pop();
        auto left=b,right=b;
        left.r[split]=right.l[split]=b.l[split]+span/2;
        c.process(left);c.process(right);
        left.low=max(left.low,b.low);right.low=max(right.low,b.low);
        queue.push(left);queue.push(right);
    }
    I low=queue.top().low;
    assert(low<=c.best);
    for(int i=0;i<n;i++)w[i]=c.witness[i];
    info[0]=c.nodes;info[1]=c.best;
    return low;
}
