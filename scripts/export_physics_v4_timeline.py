"""Export optional room heat, calibrated optics and a separate planar material state.

Input room: one rectangular no-HVAC compartment, a prescribed physical-MW
source_schedule, Y-up world bounds/source in metres, ambient_c, fixed exterior
door_area_m2 and (for an open door) door_span_y_m=[sill_y,head_y]. An --air-mask
is mandatory: do not silently overwrite the temperature of a wall or another room.
Outside it the native fields are copied. This is not a coupled CFD/fire-growth solver.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.ndimage import label as label_components

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_fixed_room_timeline import sha, shape_header
from scripts.prepare_plume_exchange_profile import material_values, BASE, RULE, KEYS
from utils.fire_world.calibrated_smoke import RoomSmokeInputs
from utils.fire_world.cargo_layer_smoke import CargoLayerSmoke
from utils.fire_world.compartment_heat import CompartmentHeat
from utils.fire_world.material_front import FrontConfig, MaterialFront
from utils.fire_world.plume_exchange import effective_profile
from utils.fire_world.v4_smoke import FixedRoomV4Smoke

HEAT = ROOT/"configs/fire_world/compartment_heat_joint_v4.json"


def readjson(path):
    return json.loads(Path(path).read_text())


def load_models(room, fuel, hp, duration, mode):
    spec=readjson(room)
    if spec.pop("mechanical_ventilation",None)!="off" or "ambient_c" not in spec or "source_schedule" not in spec:
        raise ValueError("Explicit no-HVAC room, ambient_c and source_schedule in physical MW required")
    span=spec.pop("door_span_y_m",None)
    volume=spec.pop("free_volume_m3",None)
    inp=RoomSmokeInputs(**spec)
    b=np.array(inp.bounds_xyz_m,dtype=float); vol=np.prod(b[3:]-b[:3])
    if volume is not None and not np.isclose(volume,vol,rtol=1e-5):
        raise ValueError("This heat model requires a single rectangular gas volume; no cargo holds/multi-room masks")
    if inp.door_area_m2:
        if span is None or len(span)!=2 or not (b[1]<=span[0]<span[1]<=b[4]):
            raise ValueError("An open room requires an explicit door_span_y_m in world coordinates")
        if not np.isclose(span[0],b[1]):raise ValueError("Heat model supports a floor-level doorway only")
        height=span[1]-span[0]
    else:
        if span is not None:raise ValueError("Closed room must not specify an open door span")
        height=0.
    optics=material_values(readjson(fuel))
    hconfig=readjson(hp)
    if "heptane" in hconfig.get("scope","").lower():
        ref=material_values(readjson(ROOT/"configs/fire_world/material_nrc_heptane_v1.json"))
        if any(not np.isclose(optics[k],ref[k],rtol=1e-8,atol=0) for k in KEYS):
            raise ValueError("The shipped heptane heat profile cannot silently be applied to a different fuel; supply an independent --heat-profile")
    base=readjson(BASE); base["material"]=optics
    profile=effective_profile(inp,base,readjson(RULE))
    if mode=="v3":sm=CargoLayerSmoke(inp,profile,duration,free_volume_m3=vol)
    elif mode=="door-v4":sm=FixedRoomV4Smoke(inp,profile,duration,free_volume_m3=vol,opening_vertical_span_m=span)
    else:raise ValueError("Unknown smoke model")
    return inp,CompartmentHeat(inp,hconfig,duration,door_height_m=height),sm


class PlanarMaterial:
    """One plane of labelled material cells; drive from the immediately adjacent AIR cell."""
    def __init__(self, faces, forced, air, v, times, unforced, ambient):
        m=np.load(faces,allow_pickle=False,mmap_mode="r")
        if m.shape!=air.shape or m.dtype.kind!="i":raise ValueError("faces must be a signed integer native-grid array")
        codes=np.unique(m[m!=0])
        if len(codes)!=1 or abs(codes[0]) not in (1,2,3):raise ValueError("One explicit normal (+/-1=X, 2=Y, 3=Z) per planar export required")
        c=int(codes[0]); ax=abs(c)-1
        inds=np.array(np.nonzero(m)).T
        if len(np.unique(inds[:,ax]))!=1 or np.any(air[tuple(inds.T)]):
            raise ValueError("Material must be coplanar solid cells outside the air mask")
        gas=inds.copy();gas[:,ax]+=int(np.sign(c))
        if np.any(gas<0) or np.any(gas>=air.shape) or not np.all(air[tuple(gas.T)]):
            raise ValueError("Every marked face must have an immediately adjacent in-room air cell")
        proj=np.delete(inds,ax,axis=1);proj-=proj.min(axis=0)
        self.ij=tuple(proj.T)
        mask=np.zeros(proj.max(axis=0)+1,dtype=bool);mask[self.ij]=True
        self.front=MaterialFront(mask,v,config=FrontConfig(ambient_c=float(ambient)))
        self.solid=tuple(inds.T);self.gas=tuple(gas.T);self.coords=inds;self.normal=c
        self.forced=None; self.excluded=np.zeros(len(inds),bool)
        if (forced is None)!=bool(unforced):raise ValueError("Supply --forced-mask or explicitly --no-forced-material, not both")
        if forced is not None:
            self.forced=np.load(forced,allow_pickle=False,mmap_mode="r")
            if self.forced.dtype!=np.bool_ or self.forced.shape!=(len(times),*air.shape):
                raise ValueError("Forced schedule must have bool shape [native times, X, Y, Z]")
            for frame in self.forced:
                selected=frame[self.solid]
                if frame.sum()!=selected.sum():raise ValueError("A prescribed material seed lies outside the declared surface")
                self.excluded |= selected
        self.gas2d=np.zeros_like(mask,dtype=float);self.f2d=np.zeros_like(mask)
        self.bits=np.empty((len(times),(len(inds)+7)//8),np.uint8)

    def step(self,i,t,frame):
        self.gas2d[self.ij]=frame[self.gas]
        if self.forced is not None:self.f2d[self.ij]=self.forced[i][self.solid]
        active=self.front.update(t,self.gas2d,forced_mask=self.f2d)
        self.bits[i]=np.packbits(active[self.ij]&~self.excluded,bitorder="little")

    def save(self, stage, times, shape, origin, pitch):
        arrivals=self.front.first_arrival_s[self.ij].copy();arrivals[self.excluded]=np.nan
        np.savez_compressed(stage/"material_front.npz",times=times,cell_xyz=self.coords,
            active_bits=self.bits,externally_forced_ever=self.excluded,first_arrival_s=arrivals,
            normal_axis_code=self.normal,grid_shape=shape,origin=origin,voxel_m=pitch)


def export(native,room,fuel,air_mask,dest,*,heat_profile=HEAT,smoke="v3",faces=None,forced=None,unforced=False):
    native,dest=Path(native).resolve(),Path(dest).resolve()
    if native.name!="timeline.npz" or dest.exists() or native.parent in dest.parents:
        raise ValueError("Use a native timeline.npz and a separate NEW output plan directory")
    if faces is None and (forced is not None or unforced):raise ValueError("Missing material faces")
    dest.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(native) as zin,tempfile.TemporaryDirectory(dir=dest.parent,prefix=".v4-stage-") as tmp:
        stage=Path(tmp)/"plan";stage.mkdir()
        names=zin.namelist()
        if len(set(names))!=len(names) or not {"temp.npy","smoke.npy","flame.npy","times.npy"}.issubset(names):
            raise ValueError("Invalid native timeline members")
        side=native.parent/"timeline_meta.json"
        if side.is_file():meta=readjson(side)
        else:
            with zin.open("meta_json.npy") as f:meta=json.loads(str(np.load(f,allow_pickle=False).item()))
        if "physics_v4" in meta or "smoke_overlay" in meta:raise ValueError("Expected an unmodified native timeline, not an existing overlay")
        with zin.open("times.npy") as f:times=np.load(f,allow_pickle=False)
        if times.ndim!=1 or len(times)<2 or times[0]!=0 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ValueError("Expected strictly increasing finite native times from zero")
        v=float(meta["voxel_m"]); origin=np.asarray(meta["origin"],float); shp=tuple(meta["shape"])
        if not np.isfinite(v) or v<=0 or origin.shape!=(3,) or not np.isfinite(origin).all() or len(shp)!=3 or min(shp)<=0:
            raise ValueError("Invalid XYZ native grid")
        inp,heat,opt=load_models(room,fuel,heat_profile,float(times[-1]),smoke)
        if "ambient_c" in meta and not np.isclose(float(meta["ambient_c"]),inp.ambient_c,atol=.02):
            raise ValueError("Native and declared room ambient differ")
        bounds=np.array(inp.bounds_xyz_m)
        if np.any(bounds[:3]<origin-1e-5) or np.any(bounds[3:]>origin+v*np.asarray(shp)+1e-5):
            raise ValueError("Room is not contained in the native grid")
        air=np.load(air_mask,allow_pickle=False,mmap_mode="r")
        if air.dtype!=np.bool_ or air.shape!=shp:raise ValueError("Air mask must be registered bool XYZ at native resolution")
        if label_components(air)[1]!=1:raise ValueError("Expected one connected compartment in the air mask")
        indices=np.array(np.nonzero(air)).T
        if not len(indices):raise ValueError("Empty air mask")
        idx=tuple(indices.T);xyz=origin+(indices+.5)*v
        if np.any(xyz<bounds[:3]-1e-5) or np.any(xyz>bounds[3:]+1e-5):raise ValueError("Air mask includes centres outside declared room")
        front=None if faces is None else PlanarMaterial(faces,forced,air,v,times,unforced,inp.ambient_c)
        assets={"native":native,"room":room,"material_optics":fuel,"heat_profile":heat_profile,"air_mask":air_mask,
                "smoke_base":BASE,"smoke_turnover":RULE}
        if faces is not None:assets["material_faces"]=faces
        if forced is not None:assets["forced_schedule"]=forced
        info={"temperature_model":"compartment_heat_v4","heat_profile_filename":Path(heat_profile).name,
              "smoke_model":smoke,"changed_gas_cells":len(indices),
              "flame":"native gas-phase field, unchanged; no synthetic flame painted at surface activations",
              "material_front":None if front is None else {"file":"material_front.npz","cells":len(front.coords),
                  "kind":"one-way finite-reservoir planar material activity; not calorimetric or validated target ignition",
                  "forcing":"explicitly unforced" if unforced else "external schedule; excluded across entire record"},
              "bounds_xyz_m":list(inp.bounds_xyz_m),"source_units":"physical MW","sha256":{k:sha(Path(p)) for k,p in assets.items()}}
        meta=dict(meta,physics_v4=info);metadata=json.dumps(meta,indent=2,allow_nan=False)
        with ZipFile(stage/"timeline.npz","w",compression=ZIP_DEFLATED,compresslevel=3) as zout:
            for name in names:
                if name in {"meta.npy","meta_json.npy","temp.npy","smoke.npy"}:continue
                if name=="flame.npy":
                    with zin.open(name) as f:
                        fs,_,_=shape_header(f)
                        if tuple(fs)!=(len(times),*shp):raise ValueError("Mismatching flame grid")
                with zin.open(name) as src,zout.open(name,"w",force_zip64=True) as dst:shutil.copyfileobj(src,dst,1<<20)
            for name,model in (("temp",heat.temperature),("smoke",opt.smoke)):
                with zin.open(name+".npy") as src,zout.open(name+".npy","w",force_zip64=True) as dst:
                    shape,fort,dtype=shape_header(src)
                    if fort or tuple(shape)!=(len(times),*shp) or dtype.kind!="f":raise ValueError("Mismatching field or dtype")
                    np.lib.format.write_array_header_2_0(dst,dict(descr=np.lib.format.dtype_to_descr(dtype),shape=shape,fortran_order=False))
                    size=int(np.prod(shp))*dtype.itemsize
                    for i,t in enumerate(times):
                        data=src.read(size)
                        if len(data)!=size:raise ValueError("Truncated native frame")
                        frame=np.frombuffer(data,dtype=dtype).reshape(shp).copy()
                        values=model(xyz,float(t))
                        if not np.isfinite(values).all() or np.any(np.abs(values)>np.finfo(dtype).max):raise ValueError("Invalid field prediction")
                        frame[idx]=values
                        if name=="temp" and front is not None:front.step(i,float(t),frame)
                        dst.write(frame.tobytes())
                    if src.read(1):raise ValueError("Extra native data")
            with zout.open("meta_json.npy","w") as f:np.lib.format.write_array(f,np.array(metadata),allow_pickle=False)
        if front is not None:front.save(stage,times,shp,origin,v)
        (stage/"timeline_meta.json").write_text(metadata+"\n")
        # Reserve the public directory exclusively; FireWorld only sees a complete timeline.
        dest.mkdir()
        for p in ("timeline_meta.json","material_front.npz","timeline.npz"):
            if (stage/p).exists():(stage/p).rename(dest/p)
    return info


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("native","room","fuel","air-mask","out"):ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--heat-profile",default=HEAT,type=Path);ap.add_argument("--smoke",choices=("v3","door-v4"),default="v3")
    ap.add_argument("--material-faces",type=Path)
    group=ap.add_mutually_exclusive_group();group.add_argument("--forced-mask",type=Path);group.add_argument("--no-forced-material",action="store_true")
    a=ap.parse_args();print(json.dumps(export(a.native,a.room,a.fuel,a.air_mask,a.out,heat_profile=a.heat_profile,
        smoke=a.smoke,faces=a.material_faces,forced=a.forced_mask,unforced=a.no_forced_material),indent=2))
