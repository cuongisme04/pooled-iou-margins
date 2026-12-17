from pools import lead,F
J=1<<20
def bracket(T,U,trial):
    # Endpoints at one and two already established.
    a,b=J,2*J;w=trial.trial(F(2))
    assert lead(T,U,w)<=0
    while b>a+1:
        q=(a+b)//2;L=F(q,J);v=trial.trial(L)
        if lead(T,U,v)<=0:w=v;b=q
        else:a=q
    return F(b,J),w
