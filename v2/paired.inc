// Secondary enclosure with a common multiplier. Every integer interval is
// measured in units of 1/S. Denominators of normalised ratios are positive.
struct Interval {
    I l,h;
    Interval operator-(const Interval& y) const {return {l-y.h,h-y.l};}
    Interval operator+(const Interval& y) const {return {l+y.l,h+y.h};}
    Interval operator*(const Interval& y)const {
        Z a=Z(l)*y.l,b=Z(l)*y.h,c=Z(h)*y.l,d=Z(h)*y.h;
        return {down(min(min(a,b),min(c,d)),S),-down(-max(max(a,b),max(c,d)),S)};
    }
    Interval meet(const Interval& y)const {
        Interval v{max(l,y.l),min(h,y.h)};assert(v.l<=v.h);return v;
    }
};
Interval frac(I p,I q){return {down(Z(S)*p,q),-down(-Z(S)*p,q)};}
Interval range(const I*x,const I*y,const V&l,const V&r,const V&v,int n){
    Term term{n,1,x,y};auto ref=term.at(v);
    auto low=term.edge(l,r,1),hi=term.edge(l,r,-1);
    auto a=frac(low.x,ref.x),b=frac(low.y,ref.y),c=frac(hi.x,ref.x),d=frac(hi.y,ref.y);
    return {down(Z(S)*a.l,b.h),-down(-Z(S)*c.h,d.l)};
}
I paired(const vector<Term>& terms,const V&l,const V&r,const V&v,I val,int n){
    V ones{};ones.fill(1);
    I sv=0,sl=0;
    for(int i=0;i<n;i++){sv+=v[i];sl+=l[i];}
    V bot{},top{};
    int k=terms.size()/2;
    for(int j=0;j<k;j++){
        auto &a=terms[j],&b=terms[j+k];
        auto x=a.at(v),y=b.at(v);
        auto ax=frac(x.x,x.y),by=frac(y.x,y.y);
        auto u=range(ones.data(),a.u,l,r,v,n),w=range(ones.data(),b.u,l,r,v,n);
        Interval one{S,S};
        auto diff=(u-w).meet(u*(one-range(a.u,b.u,l,r,v,n)));
        for(int i=0;i<n;i++)if(l[i]<r[i]){
            Interval X{a.lower(i,ax.l,ax.h,x.y,x.y,1),-a.lower(i,ax.l,ax.h,x.y,x.y,-1)};
            Interval Y{b.lower(i,by.l,by.h,y.y,y.y,1),-b.lower(i,by.l,by.h,y.y,y.y,-1)};
            auto both=(u*X-w*Y).meet(w*(X-Y)+diff*X).meet(u*(X-Y)+diff*Y);
            bot[i]+=both.l;top[i]+=both.h;
        }
    }
    Z correction=0;
    for(int i=0;i<n;i++)correction+=min(Z(0),min(Z(r[i]-v[i])*bot[i],Z(l[i]-v[i])*top[i]));
    // At most 8*4*2*21*5*S*H ticks times 8*5H, within signed 128 bits.
    if(correction*sv<-Z(2)*k*S*H*sl)return -k*S;
    return val+down(correction*sv,H*sl);
}
