"""Opt-in prescribed-fire heat field for one rectangular, naturally vented compartment.

Two air control volumes exchange sensible heat with each other, the opening,
and two lumped lining masses. The source's radiant share goes to the linings;
the convective share enters the upper air. Heskestad-like entrainment scaling
in kW, kg/s and metres (NIST SP 1026, eq. 3.32) is used as a characteristic
flow, not a full CFAST plume. Constant reference density, no pressure or
oxygen solver, no heat-flux/thermocouple observation or ignition prediction.
"""
import math
import numpy as np
from scipy.special import erf, expit


MODEL="compartment_heat_v4"
DEFAULTS=dict(wall_transfer_w_m2k=17., wall_capacity_j_m2k=35000.,
              mixing_fraction=0.25, interface_fraction=0.35)
BOUNDS=dict(wall_transfer_w_m2k=(5.,50.), wall_capacity_j_m2k=(8000.,110000.),
            mixing_fraction=(0.025,0.70), interface_fraction=(.22,.55))

class CompartmentHeat:
    """Use RoomSmokeInputs with [s, MW] fuel power and Y-up coordinates.

    Configurable physics is explicit; no access to scenes, measured responses,
    FDS outputs or probe locations. temperature() samples the reconstructed
    gas field without mutating the simulator's reaction/ignition state.
    """
    def __init__(self,inputs,profile,duration_s,dt_s=1.,door_height_m=None):
        if profile.get("model")!=MODEL: raise ValueError("Unknown heat profile")
        p=profile["parameters"]
        if set(p)!=set(BOUNDS) or any(not lo<=float(p[k])<=hi for k,(lo,hi) in BOUNDS.items()):
            raise ValueError("Missing, unknown or out-of-range heat closure")
        b=np.asarray(inputs.bounds_xyz_m,float); self.pos=np.asarray(inputs.source_xyz_m,float)
        s=np.asarray(inputs.source_schedule,float); duration_s=float(duration_s); dt_s=float(dt_s)
        self.ambient=float(inputs.ambient_c); ad=float(inputs.door_area_m2)
        if (b.shape!=(6,) or self.pos.shape!=(3,) or not np.isfinite(np.r_[b,self.pos]).all()
            or np.any(b[3:]<=b[:3]) or np.any(self.pos<b[:3]) or np.any(self.pos>b[3:])
            or s.ndim!=2 or s.shape[1]!=2 or not len(s) or not np.isfinite(s).all()
            or s[0,0]!=0 or np.any(s<0) or not np.all(np.diff(s[:,0])>0)
            or not (math.isfinite(duration_s) and duration_s>0 and math.isfinite(dt_s) and 0<dt_s<=5)
            or not math.isfinite(ad) or ad<0 or not math.isfinite(self.ambient) or self.ambient<=-273):
            raise ValueError("Invalid room, schedule, source, door or clock")
        self.lo=b[:3]; self.hi=b[3:]; x,h,z=b[3:]-b[:3]; area=x*z; perimeter=2*(x+z)
        hd=float(min(h,math.sqrt(ad)) if door_height_m is None else door_height_m)
        if not math.isfinite(hd) or hd<0 or (ad and not 0<hd<=h): raise ValueError("Invalid opening height")
        self.radiant_fraction=float(profile.get("radiant_fraction",0.44))
        self.source_radius=float(profile.get("source_radius_m",.80))
        if not 0<=self.radiant_fraction<1 or not 0<self.source_radius<math.inf: raise ValueError("Invalid source physics")
        self.interface=p["interface_fraction"]*h; self.width=.095*h
        # Integral of the smooth interface weight sets the matching air masses.
        depth=self.width*(np.logaddexp(0,(h-self.interface)/self.width)-np.logaddexp(0,-self.interface/self.width))
        rho=101325./(287.05*(273.15+self.ambient)); cp=1005.
        lateral_hi=area+perimeter*depth; lateral_lo=area+perimeter*(h-depth)
        cap=np.array([rho*cp*area*depth,rho*cp*area*(h-depth),
                      p["wall_capacity_j_m2k"]*lateral_hi,p["wall_capacity_j_m2k"]*lateral_lo])
        hu,hl=p["wall_transfer_w_m2k"]*lateral_hi,p["wall_transfer_w_m2k"]*lateral_lo
        ku,kl=4.0*lateral_hi,4.0*lateral_lo  # effective through-lining loss to ambient [W/K]
        self.times=np.linspace(0,duration_s,math.ceil(duration_s/dt_s)+1); dt=self.times[1]
        power=1e6*np.interp(self.times[:-1]+dt*.5,s[:,0],s[:,1],right=s[-1,1])
        self.q_kw=1000.*(1-self.radiant_fraction)*np.interp(self.times,s[:,0],s[:,1])
        history=np.zeros((len(self.times),4)); energy_in=vent_loss=rear_loss=0.
        T0=273.15+self.ambient; zent=max(.20,self.interface-(self.pos[1]-b[1]))
        dhcoef=.24*rho*ad*math.sqrt(9.81*hd); fc=1.-self.radiant_fraction
        # Convert all link fluxes to watts before the explicit energy update.
        tu=tl=wu=wl=0.; cu,cl,cwu,cwl=cap
        for j,q in enumerate(power,1):
            qc_kw=.001*fc*q
            ment=.071*qc_kw**(1/3)*zent**(5/3)+.0018*qc_kw
            km=cp*p["mixing_fraction"]*ment; kvmax=cp*dhcoef
            n=max(1,math.ceil(dt*max((km+kvmax+hu)/cu,(km+kvmax+hl)/cl,(hu+ku)/cwu,(hl+kl)/cwl)/.75))
            if n>1000: raise ValueError("Room is too stiff for this model")
            ds=dt/n
            for _ in range(n):
                kv=kvmax*math.sqrt(max(tu,0.)/(T0+max(tu,0.)))
                exchange=km*(tu-tl); wup=hu*(tu-wu); wlo=hl*(tl-wl)
                dtu=fc*q-exchange-wup-kv*(tu-tl)
                dtl=exchange-wlo-kv*tl
                qr=(1-fc)*q; drup=.60*qr+wup-ku*wu; drlo=.40*qr+wlo-kl*wl
                energy_in+=ds*q; vent_loss+=ds*kv*tu; rear_loss+=ds*(ku*wu+kl*wl)
                tu+=ds*dtu/cu; tl+=ds*dtl/cl; wu+=ds*drup/cwu; wl+=ds*drlo/cwl
            history[j]=(tu,tl,wu,wl)
        if not np.isfinite(history).all() or np.min(history)<-1e-7: raise ValueError("Invalid heat state")
        self.rises=history; self.capacities_j_k=cap
        self.budget_j={"prescribed":energy_in,"exhaust":vent_loss,"external_wall":rear_loss,"stored":float(history[-1]@cap)}
        self.budget_j["residual"]=energy_in-vent_loss-rear_loss-self.budget_j["stored"]

    def _evaluate(self,points,ts):
        pts=np.asarray(points,float); ts=np.asarray(ts,float)
        if (pts.ndim!=2 or pts.shape[1]!=3 or not np.isfinite(pts).all() or ts.ndim!=1
            or not np.isfinite(ts).all() or np.any(ts<0) or np.any(ts>self.times[-1])): raise ValueError("Invalid query")
        y=pts[:,1]-self.lo[1]; w=expit((y-self.interface)/self.width)
        u=np.interp(ts,self.times,self.rises[:,0]); l=np.interp(ts,self.times,self.rises[:,1])
        bulk=l[:,None]+(u-l)[:,None]*w
        # Subgrid plume redistribution with exact zero horizontal integral:
        # Gaussian mean computed analytically even for an off-centre fire.
        zrel=np.maximum(pts[:,1]-self.pos[1],0.)
        radius=self.source_radius+.13*zrel
        r2=(pts[:,0]-self.pos[0])**2+(pts[:,2]-self.pos[2])**2
        kernel=np.exp(-r2/radius**2); gmean=np.ones(len(y))
        for d in [0,2]:
            gmean*=.5*np.sqrt(np.pi)*radius/(self.hi[d]-self.lo[d])*(
                erf((self.hi[d]-self.pos[d])/radius)+erf((self.pos[d]-self.lo[d])/radius))
        q=np.interp(ts,self.times,self.q_kw)[:,None]
        mp=.071*np.cbrt(q)*np.maximum(zrel,.20)**(5/3)+.0018*q
        anomaly=np.divide(q,1.005*mp,out=np.zeros_like(mp),where=mp>0)
        anomaly=np.minimum(anomaly,bulk/np.maximum(gmean,1.e-15))
        rise=bulk+anomaly*(kernel-gmean)
        inside=np.all((pts>=self.lo)&(pts<=self.hi),axis=-1)
        return self.ambient+np.where(inside,rise,0.)

    def temperature(self,points_xyz_m,time_s):
        """Absolute °C at a scalar simulation time, arbitrary (...,3) Y-up points."""
        pts=np.asarray(points_xyz_m,float)
        if pts.ndim<1 or pts.shape[-1]!=3 or np.ndim(time_s)!=0: raise ValueError("Expected (...,3) points and scalar time")
        return self._evaluate(pts.reshape(-1,3),[time_s])[0].reshape(pts.shape[:-1])

    def temperature_series(self,points_xyz_m,times_s):
        """Absolute °C, shape (times, points); thermocouple dynamics not simulated."""
        return self._evaluate(points_xyz_m,times_s)
