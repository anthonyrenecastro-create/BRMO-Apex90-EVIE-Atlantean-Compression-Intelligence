"""T3n-inspired two-field advisory controller, not the full ten-field IFT.
Graph vertices are memory objects; edges express explicit grouping. All state
and decisions are advisory; no allocation, deletion or code execution here.
"""
from __future__ import annotations
import numpy as np

class FieldAdvisor:
    def __init__(self, *, dt=.2, max_nodes=64):
        if not 0 < dt <= .25 or not 1 <= max_nodes <= 128: raise ValueError('unsafe controller settings')
        self.dt, self.max_nodes = dt, max_nodes
        self.state = {}
        self.last_error = None

    def propose(self, entries, *, pressure=0., target='ram'):
        """Rank residents from lowest to highest retention. None = use LRU.
        Implicit graph diffusion and fourth-order damping; bounded forcing;
        positive log relaxation. Limited to the most recently accessed nodes.
        """
        if not np.isfinite(pressure) or not 0 <= pressure <= 1: raise ValueError('pressure must be in [0,1]')
        selected = sorted(entries, key=lambda e:(-e.accessed,e.key))[:self.max_nodes]
        if not selected:
            self.state.clear(); return []
        try:
            n = len(selected); dt = self.dt
            a = np.zeros((n,n), dtype=np.float64)
            for i,e in enumerate(selected):
                for j in range(i):
                    if e.group and e.group == selected[j].group: a[i,j]=a[j,i]=1.
            deg = a.sum(axis=1); L = (a-np.diag(deg))/max(1.,float(deg.max()))
            now = max(e.accessed for e in selected)
            recency = np.array([np.exp(-min(now-e.accessed,1000)/16.) for e in selected])
            frequency = np.array([min(e.reads,20)/20. for e in selected])
            demand = .65*recency+.35*frequency
            phi = np.array([self.state.get(e.opaque_id,(0.,1.))[0] for e in selected])
            rho = np.array([self.state.get(e.opaque_id,(0.,1.))[1] for e in selected])
            # phi1: r=-1, D=.15, kappa=.04, cubic=.1; source <=1.2.
            # Implicit dissipative linear terms; explicit bounded nonlinearity.
            forcing = demand-.4*pressure+.1*(rho-1.)
            phi = np.linalg.solve((1+dt)*np.eye(n)-dt*.15*L+dt*.04*(L@L),
                                  phi+dt*(-.1*phi**3+forcing))
            # phi5: positivity-preserving implicit diffusion and exact reaction
            # d rho/dt=-omega*rho*log(rho/rho0), then convex bounded forcing.
            rho = np.linalg.solve(np.eye(n)-dt*.1*L,rho)
            if np.any(rho <= 0): raise FloatingPointError('resource field nonpositive')
            rho = np.exp(np.log(rho)*np.exp(-.5*dt))
            rho = (1-dt)*rho+dt*(.5+demand+.2*np.tanh(phi))
            if not np.all(np.isfinite(phi)) or not np.all(np.isfinite(rho)) or np.max(np.abs(phi))>4 or np.min(rho)<=0 or np.max(rho)>4:
                raise FloatingPointError('field bounds violated')
            self.state = {e.opaque_id:(float(phi[i]),float(rho[i])) for i,e in enumerate(selected)}
            score = demand+.25*phi+.15*(rho-1.)
            self.last_error = None
            # Unobserved residents get baseline priority, not arbitrary field scores.
            unselected = sorted((e for e in entries if e.tier==target and e.opaque_id not in self.state),key=lambda e:(e.accessed,e.key))
            ranked = sorted(((float(score[i]),e.accessed,e.key) for i,e in enumerate(selected) if e.tier==target))
            return [e.key for e in unselected]+[x[2] for x in ranked]
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError, ValueError) as exc:
            self.last_error = type(exc).__name__; self.state.clear(); return None
