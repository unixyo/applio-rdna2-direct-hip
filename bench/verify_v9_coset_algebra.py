#!/usr/bin/env python3
"""Exact rational proof of F(4,3), split-tap folding, cosets, and adjoint indexing."""
from fractions import Fraction as Q
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BT = [[4,0,-5,0,1,0], [0,-4,-4,1,1,0], [0,4,-4,-1,1,0],
      [0,-2,-1,2,1,0], [0,2,-1,-2,1,0], [0,4,0,-5,0,1]]
G = [[Q(1,4),0,0], [Q(-1,6)]*3, [Q(-1,6),Q(1,6),Q(-1,6)],
     [Q(1,24),Q(1,12),Q(1,6)], [Q(1,24),Q(-1,12),Q(1,6)], [0,0,1]]
AT = [[1,1,1,1,1,0],[0,1,-1,2,-2,0],[0,1,1,4,4,0],[0,1,-1,8,-8,1]]

def transformed(x, w, D):
    T, K = len(x), len(w)
    groups, pad = (K+2)//3, (K-1)//2
    out = [None]*T
    tiles = (((T+D-1)//D)+3)//4
    for q in range(tiles):
        for r in range(D):
            products = [Q(0)]*6
            for g in range(groups):
                d = [x[t] if 0 <= t < T else Q(0)
                     for t in [(4*q+j+3*g-pad)*D+r for j in range(6)]]
                wg = [w[3*g+j] if 3*g+j < K else Q(0) for j in range(3)]
                for a in range(6):
                    products[a] += sum(BT[a][j]*d[j] for j in range(6))*sum(G[a][j]*wg[j] for j in range(3))
            for i in range(4):
                t = (4*q+i)*D+r
                if t < T:
                    assert out[t] is None, "duplicate output from residue/tile mapping"
                    out[t] = sum(AT[i][a]*products[a] for a in range(6))
    assert all(v is not None for v in out), "incomplete coset scatter"
    return out

def direct(x, w, D):
    T, K = len(x), len(w)
    return [sum(w[k]*x[s] for k in range(K) if 0 <= (s:=t+(k-(K-1)//2)*D) < T)
            for t in range(T)]

def main():
    identities = 0
    for i in range(4):
        for j in range(3):
            for k in range(6):
                got = sum(AT[i][a]*G[a][j]*BT[a][k] for a in range(6))
                assert got == int(k == i+j), (i,j,k,got)
                identities += 1
    cases=[]
    for T in (1,2,5,17,32,33):
        for D in (1,3,5):
            for K in (3,7,11):
                x=[Q((i*7+3)%17-8,5) for i in range(T)]
                w=[Q((i*5+1)%13-6,7) for i in range(K)]
                dy=[Q((i*11+2)%19-9,3) for i in range(T)]
                y=transformed(x,w,D)
                dx=transformed(dy,list(reversed(w)),D)
                assert y==direct(x,w,D)
                assert dx==direct(dy,list(reversed(w)),D)
                assert sum(a*b for a,b in zip(y,dy))==sum(a*b for a,b in zip(x,dx))
                cases.append(dict(T=T,D=D,K=K,forward_exact=True,dx_exact=True,adjoint_exact=True))
    report=dict(status="PASS",coefficient_identities=identities,cases=cases,
                transformed_multiplications_per_four_outputs={"3":6,"7":18,"11":24},
                note="Exact rational proof; floating-point accuracy and performance require GPU gates.")
    out=ROOT/"results/v9_coset_algebra.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(status=report["status"],identities=identities,cases=len(cases),output=str(out))))
if __name__=="__main__":
    main()
