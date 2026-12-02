"""Opt-in B1 entry course, replacing only selected ascending-stair columns."""
from isaaclab.utils import configclass
from isaaclab.terrains import SubTerrainBaseCfg
from . import v11_b1_course as course


@configclass
class B1EntryCourseCfg:
    enabled: bool = True
    widths: tuple = (.50, .40, .30)
    # Foundation overrides this to keep warm-up and narrow-sill exposure concurrent.
    initial_stage_distribution: tuple = (1.0, 0.0, 0.0)
    columns_per_stage: int = 2
    column_groups: tuple = ()
    stage_names: tuple = ()
    episode_window: int = 32
    promote_rate: float = .75
    demote_rate: float = .25
    warmup_B1_promote_rate: float = .65
    narrow_chain_promote_rate: float = .40
    narrow_chain_demote_rate: float = .08
    speed_error_mps: float = .20
    speed_ratio_min: float = .70
    min_tracking_seconds: float = .20
    confirmation_s: float = .06
    approach_range: tuple = (.90, 1.50)
    lateral_range: tuple = (-.15, .15)
    yaw_range: tuple = (-.08, .08)
    face_x: float = 2.5
    origin_distance: float = 1.2
    steps: int = 6
    step_height_range: tuple = (.08, .22)
    step_width: float = .30


@configclass
class B1EntryTerrainCfg(SubTerrainBaseCfg):
    function = course.mesh
    first_width: float = .50
    step_width: float = .30
    step_height_range: tuple = (.08, .22)
    face_x: float = 2.5
    origin_distance: float = 1.2
    steps: int = 6
    curriculum_rows: int = 11


def configure(cfg, counts):
    c=cfg.b1_entry_course
    if not c.enabled:return counts
    if not cfg.single_platform.start_immediately:
        raise ValueError('B1 course requires fixed mixed-terrain columns from startup')
    if not cfg.scene.terrain.terrain_generator.curriculum:
        raise ValueError('B1 course requires row-based terrain difficulty')
    n=len(c.widths);total=n*c.columns_per_stage
    if n<2 or not 0<total<counts['pyramid_stairs_inv']:
        raise ValueError('Keep ordinary ascent columns outside the B1 course')
    if tuple(sorted(c.widths,reverse=True))!=tuple(c.widths) or any(w<c.step_width for w in c.widths) or c.widths[-1]!=c.step_width:
        raise ValueError('B1 widths must narrow to the original tread width')
    if not (c.episode_window>=8 and 0<=c.demote_rate<c.promote_rate<=1 and c.confirmation_s>0
            and c.min_tracking_seconds>0 and c.speed_error_mps>0 and 0<c.speed_ratio_min<=1):
        raise ValueError('Invalid B1 progression evidence settings')
    distribution=tuple(float(x) for x in c.initial_stage_distribution)
    if len(distribution)!=len(c.widths) or any(x<0 for x in distribution) or sum(distribution)<=0:
        raise ValueError('B1 initial-stage distribution must match widths and have positive mass')
    if not (0<c.warmup_B1_promote_rate<=1 and 0<c.narrow_chain_promote_rate<=1
            and 0<=c.narrow_chain_demote_rate<c.narrow_chain_promote_rate):
        raise ValueError('Invalid width-attributed B1 promotion rates')
    if not (0.8<=c.approach_range[0]<c.approach_range[1]<c.face_x-.5
            and c.lateral_range[0]<=c.lateral_range[1] and c.yaw_range[0]<=c.yaw_range[1]):
        raise ValueError('B1 reset must stay on the approach pad with wheel clearance')
    terrain=cfg.scene.terrain.terrain_generator
    if not (c.steps>=2 and c.step_width>0 and 0<c.step_height_range[0]<=c.step_height_range[1]
            and c.origin_distance>0 and c.columns_per_stage>0 and float(c.columns_per_stage).is_integer()):
        raise ValueError('Invalid B1 terrain geometry')
    if c.face_x+max(c.widths)+(c.steps-1)*c.step_width+.8>=terrain.size[0]:
        raise ValueError('B1 course requires a final recovery deck')
    new={};terrains={};groups=[];names=[];column=0
    for name,count in counts.items():
        if name=='pyramid_stairs_inv':
            for i,width in enumerate(c.widths):
                key=f'b1_entry_{round(width*100):02d}cm';names.append(key)
                new[key]=c.columns_per_stage
                groups.append(tuple(range(column,column+c.columns_per_stage)));column+=c.columns_per_stage
                terrains[key]=B1EntryTerrainCfg(first_width=width,step_width=c.step_width,
                    step_height_range=c.step_height_range,face_x=c.face_x,origin_distance=c.origin_distance,
                    steps=c.steps,curriculum_rows=terrain.num_rows)
            count-=total
        new[name]=count;terrains[name]=terrain.sub_terrains[name];column+=count
    c.column_groups=tuple(groups);c.stage_names=tuple(names)
    terrain.sub_terrains=terrains
    return new
