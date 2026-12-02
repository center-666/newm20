"""Physical wall-contact probe for the measured riser-force adapter (no policy training)."""
import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from m20_v11.multi_terrain_guard import contact_point_riser_forces

try:
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005, device=args.device))
    wall = sim_utils.CuboidCfg(size=(.1, 1., 1.), collision_props=sim_utils.CollisionPropertiesCfg(),
                             rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True))
    wall.func('/World/probe_wall', wall, translation=(1.05, 0., .5))
    ball = RigidObject(RigidObjectCfg(
        prim_path='/World/probe_ball',
        spawn=sim_utils.SphereCfg(radius=.09, activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(), mass_props=sim_utils.MassPropertiesCfg(mass=1.)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.75,0.,.5)),
    ))
    sensor = ContactSensor(ContactSensorCfg(prim_path='/World/probe_ball',
        filter_prim_paths_expr=['/World/probe_wall'], max_contact_data_count_per_prim=32, update_period=.005))
    sim.reset()
    peak, contacts, net_peak = 0., 0, 0.
    for _ in range(100):
        velocity = torch.zeros(1,6,device=sim.device); velocity[:,0] = 1.
        ball.write_root_velocity_to_sim(velocity)
        sim.step(render=False); ball.update(.005); sensor.update(.005, force_recompute=True)
        force, point, normal, _, count, start = sensor.contact_physx_view.get_contact_data(dt=.005)
        fn, num = contact_point_riser_forces(
            force, point, normal, count, start, torch.zeros(1,3,device=sim.device),
            torch.zeros(1,device=sim.device), torch.ones(1,1,device=sim.device),
            torch.zeros(1,1,device=sim.device), torch.zeros(1,1,device=sim.device),
            torch.ones(1,1,device=sim.device), torch.ones(1,1,device=sim.device,dtype=torch.bool),
        )
        peak = max(peak,fn.item()); contacts += num.item()
        net_peak = max(net_peak, -sensor.data.net_forces_w[0,0,0].item())
    assert contacts > 0 and peak > 1., (contacts, peak, net_peak)
    assert abs(peak-net_peak) < max(.1,.02*net_peak), (peak,net_peak)
    result = dict(status='PASS', peak_riser_normal_force_n=peak, peak_net_normal_x_n=net_peak,
                  sampled_face_contacts=contacts, physics_dt_s=.005,
                  limitation='Simple physical vertical wall; not a trained staircase evaluation.')
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result),flush=True)
finally:
    app.close()
