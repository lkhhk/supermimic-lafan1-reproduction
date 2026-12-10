import argparse
import csv, json
from pathlib import Path
import numpy as np
import torch
import mjlab.tasks, supermimic.tasks
from mjlab.tasks.registry import load_env_cfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.representations import extract_actor_goal
from supermimic.tasks.task_spec import build_actor_obs_td

parser = argparse.ArgumentParser()
parser.add_argument("--motions", type=Path, required=True)
parser.add_argument("--previous", type=Path, required=True)
parser.add_argument("--current", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
data = args.motions.resolve()
names = json.loads((data/"motion_names.json").read_text())
ends = np.load(data/"motion_ends.npy")
starts = np.r_[0, ends[:-1]]
n = len(names)
device = setup_device("cuda:0")
cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
cfg.seed = 42
cfg.scene.env_spacing = 0
cfg.events = {"foot_friction": cfg.events["foot_friction"]}
cfg.events["foot_friction"].params["ranges"] = (1.,1.)
for group in cfg.observations.values():
    group.enable_corruption = False
mc = cfg.commands["motion"]
mc.motion_file = str(data)
mc.sampling_mode = "start"
mc.pose_range = mc.velocity_range = {}
mc.joint_position_range = (0.,0.)
cfg.episode_length_s = float((ends-starts).max()+10) * cfg.sim.mujoco.timestep * cfg.decimation
env = create_env(cfg, 2*n, device)
raw = env.unwrapped
cmd = raw.command_manager.get_term("motion")
rc = SuperMimicRunnerCfg()
wm = build_world_model(rc,env,device)
actors = []
for weights in (args.previous, args.current):
    actor = build_actor(rc,wm,device)
    actor.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
    actors.append(actor.eval())
def assign_starts(ids):
    for idx in ids.tolist():
        cmd.reset_to_frame(ids.new_tensor([idx]),int(starts[idx%n]))
cmd._resample_command = assign_starts
raw.reset(seed=42)
obs = env.get_observations()
assert torch.equal(obs["full_state"][:n],obs["full_state"][n:])
assert torch.equal(obs["goal"][:n],obs["goal"][n:])
assert np.array_equal(cmd.time_steps.cpu().numpy(),np.tile(starts+1,2))
ceiling = raw.step_dt * sum(r.weight for r in cfg.rewards.values() if r.weight>0)
length = np.tile(ends-starts-1,2)
active = np.ones(n*2,bool)
sums = np.zeros(n*2)
print("clips",n,"longest",max(length),"max reward",ceiling,flush=True)
with (out/"scores.csv").open("w") as f, torch.inference_mode():
    writer=csv.writer(f)
    writer.writerow(["checkpoint","motion","failed","steps","full_steps","return","normalized_return"])
    for step in range(1,max(length)+1):
        state = wm.representation.represent(obs["full_state"])
        sensor = wm.representation.compute_actor_sensor(state,wm.sim_context.read(raw))
        inputs = build_actor_obs_td({"motion":extract_actor_goal(obs["goal"])},sensor.unsqueeze(1))
        actions=torch.cat([actors[0](inputs[:n]),actors[1](inputs[n:])])
        obs,reward,done,_=env.step(actions)
        sums[active]+=reward.cpu().numpy().reshape(-1)[active]
        failed=raw.termination_manager.terminated.cpu().numpy().astype(bool)
        for idx in np.flatnonzero(active & done.cpu().numpy().reshape(-1).astype(bool)):
            assert failed[idx] or step==length[idx],(idx,step,length[idx])
            writer.writerow(["previous" if idx<n else "current",names[idx%n],int(failed[idx]),step,length[idx],sums[idx],sums[idx]/(length[idx]*ceiling)])
            active[idx]=False
        if step%500==0 or not active.any():
            f.flush(); print("step",step,"remaining",active.sum(),flush=True)
        if not active.any(): break
    assert not active.any()
env.close()

