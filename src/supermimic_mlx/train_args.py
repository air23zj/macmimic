"""The humanoid trainer's command line: the presets and the argument parser of ``python -m supermimic_mlx.train``
(which trains at import), importable without side effects so that the presets can be tested on their own."""

from __future__ import annotations

import argparse
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PRESETS = {
    # SuperMimic (paper hyperparameters, as upstream train.py's defaults)
    "supermimic": {},
    # BlinkMimic (upstream PRESET[main], without the CUDA systems flags)
    "blinkmimic": dict(pi_ema=0.995, lr=4e-4, wm_batches=5, wm_hidden="1024,1024,1024", fail_reset=0.3, contact_reward=0.25,
                       wm_structured=True, wm_mirror=0.5, pi_opt="muon", wm_opt="muon", pi_ref_skip=True, wm_only_iters=0,
                       bin_fix=True, ref_contact_fix=True, ckpt_minutes=0, eprobe_share=0.15, pi_batch=2048, pi_lr_mult=4.0,
                       lr_decay_ret=0.75, lr_decay_len=300, iterations=3500, ckpt_every=100, eprobe_async=20,
                       eprobe_start=1000, eprobe_every=125, eprobe_decay=0.7, lr_decay_by=1400),
    # InstantTrack (upstream PRESET[instanttrack])
    "xmimic": {},  # filled below: blinkmimic + overlap
    "instanttrack": dict(pi_ema=0.995, lr=4e-4, wm_batches=5, wm_hidden="1024,1024,1024", fail_reset=0.3, contact_reward=0.25),
}


PRESETS["xmimic"] = dict(PRESETS["blinkmimic"], overlap=True)
# MacMimic, first version (2026-11-17; 29 min to the strict target, 1.52x the BlinkMimic port): XMimic re-budgeted for an
# Apple-silicon GPU, where the learner is compute-bound (the policy update costs linear in the batch) and a small GPU call
# from the actor thread queues behind the learner. Policy batch 1024 (-38% per iteration; the return ends ~0.01 lower,
# recovered by the earlier step-size decay), probes from it 400 with a focus share of 0.3, their termination in numpy and
# their sweep on a worker thread, a faster policy average (fewer late failed clips than 0.995 in 3 of 4 runs).
PRESETS["macmimic_v1"] = dict(PRESETS["xmimic"], pi_batch=1024, pi_ema=0.99, lr_decay_by=1100, iterations=2000,
                              eprobe_start=400, eprobe_every=60, eprobe_tile=600, eprobe_share=0.3, eprobe_lead_min=100,
                              eprobe_lead_max=200, eprobe_np_term=True, eprobe_thread=True)
# MacMimic (2026-11-18, docs/macmimic_hillclimb.md): the first version with the world model at 8x the step size, which
# learns enough from 3 updates per iteration instead of 5 (-19% per iteration); bf16 LayerNorm; the step-size decay from
# it 800; from it 400, when the probe sweeps make the CPU the bottleneck and the GPU has slack, a policy batch of 1280,
# whose return margin pays for 10% of the policy's imagination starts drawn from the probe failures' windows (clears the
# hard clip dance1_subject1 earlier). Strict target (return >= 0.82, 0 failed clips, 3 checkpoints) at it 1400 / 1400 /
# 1500, 21.3 / 21.0 / 22.5 min on seeds 0-2: 2.04x the BlinkMimic port.
PRESETS["macmimic"] = dict(PRESETS["macmimic_v1"], wm_lr_mult=8.0, wm_batches=3, ln_bf16=True, lr_decay_by=800, pi_batch=1280,
                           pi_batch_warm=1024, pi_batch_switch=400, focus_replay=0.1)
# fine-tuning a pretrained (MuJoCo) run in SuperDex Physics: use with --init_from <run_dir>. Few worlds (SuperDex is
# ~15x slower per world), the world model adapts first (--wm_only_iters), the policy at the base learning rate; the
# source run's network flags are taken over by --init_from
PRESETS["finetune_superdex"] = dict(PRESETS["blinkmimic"], sim_backend="superdex", num_envs=256, wm_only_iters=50, pi_lr_mult=1.0,
                                    lr=1e-4, lr_decay_ret=0.0, lr_decay_by=0, eprobe_share=0.0, iterations=1000, ckpt_every=50,
                                    warmup_steps=200)
# GPC tracker (2026-11-28; SuperGPC design, docs/superpowers/specs/2026-11-26-supergpc-macmimic-design.md, section "1.
# Stage 1"): MacMimic training super-gpc's Stage 1 policy, the decoder the GPC prior and adapters later drive: a 16 x 7
# FSQ motion code, a proprioception-only decoder, the reference window relative to the robot's torso over 0-900 ms
# (stride 5 from offset 0), self-collision between the legs, and no reference skip (the prior has no reference to add:
# every action passes through the code). The world model, critic, contact reward, policy average and probes stay
# MacMimic's. precision="bf16": super-gpc trains the decoder and dynamics under bf16 autocast; the automatic choice
# (hw.py) flips between fp32 and bf16 on a noisy start-up benchmark (a reference run measured 5.81 vs 6.18 TFLOPS and
# trained in fp32, a smoke run the other way).
PRESETS["gpc_tracker"] = dict(PRESETS["macmimic"], pi_ref_skip=False, pi_fsq="16x7", pi_proprio_only=True,
                              goal_robot_relative=True, self_collision=True, goal_stride=5, precision="bf16")
# SuperGPC tracker (same section): the GPC tracker on the BlinkMimic recipe with super-gpc's Stage 1 settings where they
# differ from MacMimic's (policy batch 4,096, 10 updates of a 2048-wide world model, its probe tiles and lead-ins): the
# reference for the GPC tracker's time to target and its code usage (token perplexity). precision="bf16" as above;
# wm_mirror=0.0 (super-gpc has no mirror augmentation; BlinkMimic's 0.5 is dropped); iterations=6000 (a GPC tracker is
# harder than BlinkMimic's 3500-iteration budget; a resumed run is not bit-identical).
PRESETS["supergpc_tracker"] = dict(PRESETS["blinkmimic"], pi_ref_skip=False, pi_fsq="16x7", pi_proprio_only=True,
                                   goal_robot_relative=True, self_collision=True, goal_stride=5, pi_batch=4096,
                                   wm_batches=10, wm_hidden="2048,2048,2048", eprobe_tile=300, eprobe_lead_min=200,
                                   eprobe_lead_max=450, precision="bf16", wm_mirror=0.0, iterations=6000)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--preset", type=str, default="supermimic", choices=sorted(PRESETS))
    a("--num_envs", type=int, default=4096)
    a("--iterations", type=int, default=320_000)
    a("--buffer_steps", type=int, default=1000)
    a("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
    a("--utd_late", type=float, default=0.0, help="the --utd from iteration --utd_late_from on (0 = unchanged)")
    a("--utd_late_from", type=int, default=0)
    a("--horizon", type=int, default=32)
    a("--goal_frames", type=int, default=10)
    a("--hist", type=int, default=10)
    a("--wm_window", type=int, default=8)
    a("--wm_batches", type=int, default=10)
    a("--wm_batch", type=int, default=2048)
    a("--pi_batch", type=int, default=4096)
    a("--lr", type=float, default=2e-4)
    a("--gamma", type=float, default=0.99)
    a("--lam", type=float, default=0.95)
    a("--action_noise", type=float, default=0.1)
    a("--critic_epochs", type=int, default=5)
    a("--critic_minibatches", type=int, default=4)
    a("--wm_hidden", type=str, default="2048,2048,2048")
    a("--enc_hidden", type=str, default="2048,1024,512,256")
    a("--dec_hidden", type=str, default="2048,1024,512,256")
    a("--fail_reset", type=float, default=0.0, help="share of resets one bin before recent termination points")
    a("--pi_beta1", type=float, default=0.9)
    a("--pi_mom", type=float, default=0.0,
      help="Muon momentum of the policy from iteration --pi_mom_from (0: the optimizer's 0.95 throughout). The update "
           "direction averages ~1 / (1 - momentum) batches: a longer average is a larger effective batch at no compute")
    a("--pi_mom_from", type=int, default=0, help="first iteration of --pi_mom")
    a("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
    a("--pi_ema", type=float, default=0.0, help="Polyak average of the policy (decay per update); checkpoints store it")
    a("--pi_ema_early", type=float, default=0.0,
      help="EMA decay before --pi_ema_switch (0: --pi_ema throughout); e.g. 0.99: the average follows the fast-improving "
           "policy more closely in the fit phase, then --pi_ema smooths the tail")
    a("--pi_ema_switch", type=int, default=0, help="iteration from which --pi_ema applies (with --pi_ema_early)")
    a("--pi_ema_shadow", type=str, default="",
      help="measurement only: comma-separated extra EMA decays (0 = the live policy) checkpointed to <log_dir>/shadow_<d>/ "
           "next to every checkpoint; training and the probes use --pi_ema only")
    a("--warmup_steps", type=int, default=64)
    a("--contact_reward", type=float, default=0.0, help="weight of the contact-matching reward in imagination")
    a("--wm_structured", action=argparse.BooleanOptionalAction, default=False)
    a("--wm_mirror", type=float, default=0.0, help="share of each world-model batch replaced by its mirror image")
    a("--pi_opt", type=str, default="adam", choices=["adam", "muon"])
    a("--wm_opt", type=str, default="adam", choices=["adam", "muon"])
    a("--wm_only_iters", type=int, default=500)
    a("--bin_fix", action=argparse.BooleanOptionalAction, default=False)
    a("--pi_lr_mult", type=float, default=1.0)
    a("--lr_decay_ret", type=float, default=0.0)
    a("--lr_decay_len", type=int, default=300)
    a("--term_prob", type=float, default=1.0,
      help="probabilistic termination while training (Stubborn, arXiv 2606.12814): a training world past the termination "
           "thresholds ends with this probability per step, and the imagined termination probability is scaled the same "
           "way, so rollouts continue through a hard move instead of stopping at its entry. Probes and the evaluation "
           "keep the hard criterion (1 = hard everywhere)")
    a("--term_prob_until", type=int, default=0, help="--term_prob applies before this iteration, the hard criterion from it on (0: the whole run)")
    a("--wm_lr_mult", type=float, default=1.0, help="world-model step size as a multiple of --lr")
    a("--wm_ns_steps", type=int, default=5, help="Newton-Schulz iterations of the world model's Muon updates")
    a("--pi_ns_steps", type=int, default=5, help="Newton-Schulz iterations of the policy's Muon updates")
    a("--v_lr_mult", type=float, default=1.0, help="critic step size as a multiple of --lr")
    a("--term_margin", type=float, default=1.0,
      help="training termination thresholds (simulator, probes, imagination) x this from --term_margin_from; evaluation unchanged")
    a("--term_margin_from", type=int, default=0)
    a("--late_anneal_from", type=int, default=0, help="from this iteration, ramp the policy step size by --late_anneal_mult (0 = off)")
    a("--late_anneal_mult", type=float, default=0.25)
    a("--late_anneal_len", type=int, default=100)
    a("--late_anneal_wm", action=argparse.BooleanOptionalAction, default=False, help="--late_anneal also for the world model")
    a("--late_anneal_pi", action=argparse.BooleanOptionalAction, default=True, help="--late_anneal for the policy")
    a("--pi_lr_final", type=float, default=1.0)  # the policy LR multiplier the decay ends at (1 = the base LR)
    a("--lr_decay_by", type=int, default=0)
    a("--ref_contact_fix", action=argparse.BooleanOptionalAction, default=False)
    a("--pi_ref_skip", action=argparse.BooleanOptionalAction, default=False)
    a("--eprobe_share", type=float, default=0.0, help="evaluation-guided reset allocation (0 = off)")
    a("--eprobe_tile", type=int, default=300)
    a("--eprobe_lead_min", type=int, default=200)
    a("--eprobe_lead_max", type=int, default=450)
    a("--eprobe_every", type=int, default=250)
    a("--eprobe_start", type=int, default=1250)
    a("--eprobe_win", type=int, default=10)
    a("--eprobe_decay", type=float, default=0.5)
    a("--eprobe_async", type=int, default=0, help="sweep steps per iteration (0: the whole sweep at once)")
    a("--eprobe_until", type=int, default=0, help="no new probe sweep from this iteration on; the reset focus keeps its last state (0 = no limit)")
    a("--eprobe_resume", type=int, default=0,
      help="restart a failed probe world this many frames after its failure and keep sweeping its tile (0 = off: a "
           "failure hides every later frame of the tile, and of the next tile when it lies in that tile's lead-in)")
    a("--learner_qos", action=argparse.BooleanOptionalAction, default=False,
      help="--overlap, macOS: run the learner thread (the GPU's feeder) at user-interactive QoS so the simulator's "
           "threads cannot delay it")
    a("--learner_async", action=argparse.BooleanOptionalAction, default=False,
      help="--overlap: start evaluating the world-model updates (mx.async_eval) before the policy update's graph is "
           "built, so the GPU does not idle during the build")
    a("--presample", action=argparse.BooleanOptionalAction, default=True,
      help="--overlap: sample the next iteration's batches while the learner is still running (same buffer, same "
           "draws), so the GPU does not idle during the host-side gather")
    a("--pi_steps", type=int, default=1,
      help="policy (+ critic) updates per iteration, each on its own --pi_batch starts: more optimizer steps for the "
           "same imagination compute when paired with a smaller batch")
    a("--deficit_replay", type=float, default=0.0,
      help="share of the policy update's imagination starts drawn in proportion to exp(-deficit_temp * G_bin / G_max), "
           "G_bin the simulator's running return of the segment: the low-return segments get more of the imagination "
           "compute (the resets already favour them, but the buffer's frames stay close to uniform)")
    a("--deficit_temp", type=float, default=6.0, help="--deficit_replay: sharpness of the weights")
    a("--focus_replay", type=float, default=0.0,
      help="share of the policy update's imagination starts drawn from the windows before the probe sweeps' failures "
           "(0 = off): the reset focus of --eprobe_share applied to what the update trains on")
    a("--focus_replay_per", type=float, default=0.0,
      help="adaptive share: this much per failing probe world (failures per sweep, smoothed by --eprobe_decay), capped at "
           "--focus_replay (0: the fixed share --focus_replay)")
    a("--focus_replay_wm", type=float, default=0.0, help="the same share for the world-model windows")
    a("--focus_replay_win", type=int, default=2, help="bins before a probe failure that count as its replay window")
    a("--lr_decay_iters", type=int, default=250_000)
    a("--ckpt_every", type=int, default=2000)
    a("--ckpt_minutes", type=float, default=3.0)
    a("--keep_all_ckpts", action="store_true",
      help="keep every policy checkpoint (default: after each save, delete the weights of all but the newest, the best evaluated and the not yet evaluated ones; evaluation results and metadata stay)")
    a("--max_hours", type=float, default=None)
    a("--log_every", type=int, default=50)
    a("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
    a("--seed", type=int, default=0)
    a("--resume", type=str, default=None, help="run directory with last/ to continue from")
    a("--snap_at", type=int, default=0,
      help="write a fork point after this many iterations: <log_dir>/snap with the full training state (as last/) and "
           "the replay buffer (~1 kB per transition); --resume <log_dir>/snap --log_dir <new> continues from it with the "
           "buffer restored, so variants of the later iterations can be compared without retraining the prefix")
    a("--sim_backend", type=str, default="mujoco", choices=["mujoco", "superdex"],
      help="simulator: CPU MuJoCo (mujoco.batch) or SuperDex Physics (supermimic_mlx.sdx, --sim_threads worker processes)")
    a("--init_from", type=str, default=None,
      help="fine-tuning: start from the networks (world model, policy + EMA, critic, normalizers) of this run's last "
           "checkpoint, with fresh optimizers and schedules; its network flags are taken over")
    a("--reset_critic", action="store_true", help="--resume: start a fresh critic (and its optimizer); debugging")
    a("--init_wm_only", action="store_true",
      help="--init_from: take only the world model; the policy, its average and the critic start fresh (measures what a "
           "pretrained world model buys; not a from-scratch comparison)")
    a("--sim_threads", type=int, default=None, help="default: all CPU cores")
    a("--probe_sim_threads", type=int, default=None, help="the probe sweep's simulator threads (default: --sim_threads)")
    a("--overlap", action=argparse.BooleanOptionalAction, default=False,
      help="XMimic actor | learner: the world-model and policy updates of iteration i run on a GPU stream while the CPU "
           "simulator collects (and the probe sweep advances) with the policy and normalizers of iteration i - 1")
    a("--goal_stride", type=int, default=1, help="spacing of the K goal frames (supermimic_vibed v2: 5, ~0.9 s lookahead)")
    # the GPC tracker (super-gpc's Stage 1; presets gpc_tracker, supergpc_tracker)
    a("--pi_fsq", type=str, default="",
      help="motion code of the policy: 16x7 finite scalar quantization, 16 scalars of 7 levels (super-gpc; decoded "
           "as code / 3); '' = the 32-D tanh latent. The encoder runs in fp32 under any --precision")
    a("--pi_proprio_only", action=argparse.BooleanOptionalAction, default=False,
      help="the decoder's observations are proprioception only (93 per frame), without the reference-relative root "
           "orientation: the prior and the adapters drive the decoder with no reference")
    a("--goal_robot_relative", action=argparse.BooleanOptionalAction, default=False,
      help="the encoder's reference window relative to the robot's torso (BeyondMimic alignment, as super-gpc): frames "
           "f + goal_stride k from offset 0; not with --pi_ref_skip")
    a("--self_collision", action=argparse.BooleanOptionalAction, default=False,
      help="left-leg vs right-leg collisions of the G1 (default: robot vs ground only); MuJoCo only")
    a("--critic_clamp", action=argparse.BooleanOptionalAction, default=False,
      help="clamp critic values to the maximum attainable discounted return (supermimic_vibed v2)")
    a("--pi_batch_warm", type=int, default=0,
      help="compute schedule: policy batch for iterations < --pi_batch_switch (0 = off); cheap updates while the world "
           "model and the policy ramp up, the full --pi_batch afterwards")
    a("--pi_steps_warm", type=int, default=0,
      help="compute schedule: --pi_steps before --pi_batch_switch (0 = off); e.g. --pi_batch_warm 512 --pi_steps_warm 2: "
           "twice the optimizer steps on half batches while progress is step-limited, full batches for the tail")
    a("--horizon_warm", type=int, default=0, help="compute schedule: imagination horizon before --pi_batch_switch (0 = off)")
    a("--wm_batches_warm", type=int, default=0, help="compute schedule: world-model updates per iteration before --pi_batch_switch (0 = off)")
    a("--pi_batch_switch", type=int, default=0, help="first iteration of the full compute (the end of the --*_warm settings)")
    a("--ns_bf16", action=argparse.BooleanOptionalAction, default=False,
      help="with --precision bf16: Muon's Newton-Schulz iteration in bf16 (as torch.optim.Muon). Off by default: no "
           "measurable speedup here (Muon is ~2%% of an iteration) and the validated runs used fp32")
    a("--eprobe_thread", action=argparse.BooleanOptionalAction, default=False,
      help="--overlap: run each iteration's probe-sweep chunk on a worker thread (own GPU stream) concurrently with the "
           "collection and the learner; same sweep, same results (the final chunk still precedes its collection)")
    a("--eprobe_np_term", action=argparse.BooleanOptionalAction, default=False,
      help="probe sweep: termination in numpy instead of the reward / termination graph (no GPU round trip; the probe "
           "never uses the reward)")
    a("--reward_cpu", action=argparse.BooleanOptionalAction, default=False,
      help="--overlap: compute the actor's and the probe sweep's reward / termination heads on the CPU while the policy "
           "forwards stay on the GPU (one GPU round trip per sequential sim step instead of two)")
    a("--probe_device", type=str, default="gpu", choices=["gpu", "cpu"],
      help="--overlap: run the probe sweep's policy forwards (a few hundred worlds) on the CPU, so each sequential sweep "
           "step does not queue behind the learner on the GPU (the 4096-world actor stays on --actor_device)")
    a("--actor_device", type=str, default="gpu", choices=["gpu", "cpu"],
      help="--overlap: run the actor's and the probe sweep's policy forwards on the CPU (fp32, MLX's CPU backend), so they "
           "do not queue behind the learner on the GPU")
    a("--ln_bf16", action=argparse.BooleanOptionalAction, default=False, help="world-model LayerNorm on bf16 activations (see networks.LN_LOWP)")
    a("--fast_learner", action=argparse.BooleanOptionalAction, default=False,
      help="XMimic's learner hoisting: frames, goals and goal encodings of all imagined steps in one batch before the "
           "rollout; the windows of all world-model batches sampled at once and their updates in one compiled call")
    a("--precision", type=str, default="auto", choices=["fp32", "bf16", "auto"],
      help="MLP matmul precision (upstream autocasts to bf16); auto: measured on this GPU at startup")
    a("--profile", action="store_true", help="print a per-phase timing breakdown (adds synchronizations)")
    a("--checkpoint_bptt", action=argparse.BooleanOptionalAction, default=None,
      help="recompute each imagined step in the backward pass (saves memory; default: automatic from the GPU memory)")
    return p


def parse_args(argv=None):
    p = build_parser()
    pre, _ = p.parse_known_args(argv)
    p.set_defaults(**PRESETS[pre.preset])
    args = p.parse_args(argv)
    if args.pi_ref_skip and args.goal_robot_relative:
        p.error("--pi_ref_skip adds q_ref(f+1) read from the reference-frame goal, which --goal_robot_relative "
                "replaces: use --no-pi_ref_skip with --goal_robot_relative")
    return args
