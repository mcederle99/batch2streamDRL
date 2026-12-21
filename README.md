# batch2streamDRL

Official code for the paper **Towards Batch-to-Streaming Deep Reinforcement Learning for Continuous Control** (Riccardo De Monte*, Matteo Cederle*, Gian Antonio Susto, NeurIPS 2026, Workshop on Reinforcement Learning for Experimental Sciences) — [[web-page]](https://amco-unipd.github.io/batch2streamdrl/).

The repository contains our streaming deep RL algorithms (**SDAC** and **S2AC**), the streaming and batch baselines, and the code for Batch-to-Stream finetuning from TD3 to SDAC.

## Create the conda environment

We suggest creating a conda environment using the provided .yml file:

```
conda env create -f environment_mac.yml
```

Replace `mac` with `linux` if you are using a Linux machine. 

## Content per directory

* *batch_methods*: code for TD3 and SAC e.g. original TD3 and SAC, + normalization, evaluation code, TD3+SGDC etc.
* *streaming_methods*: code for Stream AC, AVG, SDAC, S2AC and finetuning.
* *finetuning_checkpoints*: pre-trained TD3-norm-SGDC checkpoints for the finetuning experiments (see [Finetuning checkpoints](#finetuning-checkpoints)).
* *xmls_modified*: .xml for dog-walk-v0-p, walker-run-v0-p1, and walker-run-v0-p2.
* *xmls_original*: original dm_control .xml files for dog and walker, to restore them after using the modified ones.

## Run streaming experiments

Enter into  *streaming_methods* directory:  ```cd streaming_methods```. To execute one of the algorithms:

* **Stream AC**: ```python stream_ac_continuous.py --env_name Hopper-v4 --debug```
* **AVG**: ```python avg.py --env Hopper-v4```
* **SDAC (Ours)**: ```python stream_dac_continuous.py --no_time_info --debug --target_noise y --optim adam --env_name Hopper-v4```
* **S2AC (Ours)**: ```python stream_sac_continuous.py --squash --no_time_info --optim adam --eta_decay_type reward_based --env_name Hopper-v4```

Assuming ```shimmy``` is installed, you can execute DM Control Suite experiments by specifying ```--env_name dm_control/domain-task-v0```. Example: ```--env_name dm_control/walker-run-v0```. For AVG, the argument is ```--env```.

All results are saved in a subdirectory *stream_results*. For each (algorithm, env) combination a directory is created e.g. streamdac-Hopper-v4_+,  streamdac-dm_control/quadruped-run-v0_+ (+ = addional parameters). In each directory a file *evalreturns_i.npy* , where i = seed, is created at the end of the run.

**Example**: SDAC with 0.0003 actor learning rate, adam as actor optimizer, with target noise (y = use noise target), 2 envs (Hopper-v4, dm_control/walker-run-v0)

```
code_root/
└── streaming_methods/
    └── stream_results/
        └──  streamdac-Hopper-v4_0.0003_adam_y/
        	├── evalreturns_1.npy
        	└── evalreturns_2.npy
        └──streamdac-dm_control/
        	└── walker-run-v0_0.0003_adam_y
        	  ├── evalreturns_1.npy
        	  └── evalreturns_2.npy
```

### Reproduce ablation

To disable the use of the target noise in SDAC just set ```--target_noise n```, while to not scale alpha in S2AC set ```--eta_decay_type none```

## Run batch experiments

Enter into the *batch_methods* directory: ```cd batch_methods```.

Example for **TD3+norm** on quadruped-run-v0:

```bash
python td3_continuous_action_norm.py --seed 0 --checkpoint_freq 100000 --norm_obs --norm_reward --use_ln --env_id dm_control/quadruped-run-v0
```

Example for **TD3** (no normalization, scaled reward, layer norm) on Hopper-v4:

```bash
python td3_continuous_action_norm.py --seed 0 --checkpoint_freq 100000 --env_id Hopper-v4
```

Same for **SAC+norm**:

```bash
python sac_continuous_action_norm.py --seed 0 --checkpoint_freq 100000 --norm_obs --norm_reward --use_ln --env_id dm_control/quadruped-run-v0
```

and for **SAC**:

```bash
python sac_continuous_action_norm.py --seed 0 --checkpoint_freq 100000 --env_id dm_control/quadruped-run-v0
```

## Run TD3+SGDC

Also from *batch_methods* (nsgd = SGDC for the critic):

```bash
python td3_continuous_action_norm-mix.py --seed 0 --checkpoint_freq 100000 --norm_obs --norm_reward --use_ln --env_id dm_control/quadruped-run-v0 --opt nsgd
```

## Checkpoints and results for batch methods

For each batch algorithm and environment, all logged data are saved in a specific directory. For instance, if *td3_continuous_action_norm-mix.py* (TD3 norm with the addional arg for the use of SGDC) is executed for environment *dm_control/walker-run-v0* all the results are saved in ```code_root/batch_methods/gym_results/dm_control/walker-run-v0__td3_continuous_action_norm-mix__norm-True__ln-True__batch-256__opt-nsgd```, where *norm-True* denotes the use of state normalization and scaled reward (e.g. TD3-norm), *batch-256* denotes the use of 256 as batch size and *opt-nsgd* denotes the use of SGDC as optimizer for the critic. 

### Eval results

In the directory for the couple (batch algorithm, env), a *seed_i.npz* file is created for each training seed *i*. This file is periodically updated during training, namely, it is not saved at the end of training. By ```np.load(path)["eval_returns"]``` (path = path to *seed_i.npz*), the numpy array with the average return over 10 evaluation episodes at each evaluation step (e.g. every 10_000 steps) is returned.

### Checkpoints

The argument ```--checkpoint_freq``` is used to specify the amount of steps between checkpoints. During training two files are created per checkpoint: *checkpoint_i_steps.pt* and *checkpoints_seed-i.jsonl*. *checkpoint_i_steps.pt* (for instance *checkpoint_0_1.50M.pt* for seed 0 and checkpoint at 1.5 * 10^6 steps) is a torch checkpoint with several keys:
1. actor: actor state dict
2. qf1: first q net state dict
3. qf2: second q net state dict
4. actor_opt: actor opt state dict
5. q_opt: q nets opt state dict
6. global_step
7. obs_stats: with several (key, value) for state stats. keys: mean, var, p, count
8. reward_stats: same as obs stats
9. (for SAC): alpha

*checkpoints_seed-i.jsonl* stores a json object per checkpoint for seed i. Each json object has three keys: 
1. steps: number of steps for the checkpoint
2. tag: name checkpoint e.g. *checkpoint_0_1.50M.pt*
3. avg_return: average return over 10 episodes for the agent saved in that checkpoint.

This last file is useful to have access to the performance of the agent saved at each checkpoint.

## Batch-to-Stream RL from TD3 to SDAC

Run all the commands of this section from the **root of the repository**.

### Modified environments

To use the modified versions of ```dog-walk-v0``` and ```walker-run-v0```, copy the corresponding .xml file over the one installed with dm_control. First, find the directory of the installed files:

```bash
SUITE_DIR=$(python -c "import os, dm_control.suite as s; print(os.path.dirname(s.__file__))")
```

Then run **only** the command for the environment you need:

```bash
# dog-walk-v0-p
cp xmls_modified/dm_control/dog_modified.xml "$SUITE_DIR/dog.xml"
```

```bash
# walker-run-v0-p1
cp xmls_modified/dm_control/walker_modified_1.xml "$SUITE_DIR/walker.xml"
```

```bash
# walker-run-v0-p2
cp xmls_modified/dm_control/walker_modified_2.xml "$SUITE_DIR/walker.xml"
```

This changes the environment for every script that uses the same dm_control installation. When you are done, restore the original files:

```bash
cp xmls_original/dm_control/dog.xml "$SUITE_DIR/dog.xml"
cp xmls_original/dm_control/walker.xml "$SUITE_DIR/walker.xml"
```

### Run finetuning

Choose the pre-training checkpoint that you want to use, e.g. the first one provided for ```dog-walk-v0-p```, taken at 1.50M steps of TD3 with SGDC. Then run ```finetuning_td3.py```:

```bash
python streaming_methods/finetuning_td3.py \
--seed 0 \
--env_id dm_control/dog-walk-v0 \
--debug \
--starting_checkpoint 1.50M \
--pre_training_seed 1 \
--checkpoint_dir finetuning_checkpoints/checkpoints_dog-walk-v0-p/checkpoint_1_1.50M.pt \
--mixed _mixed
```

The checkpoint is selected by ```--checkpoint_dir``` only: ```--starting_checkpoint```, ```--pre_training_seed``` and ```--mixed``` are just used to name the results directory. The results will be saved in the following path:

```
code_root/
└── finetuning_results/
    └── dm_control/
        └── dog-walk-v0_streamdac_2_1.50M_1_adam_5000_0.1_0.1_mixed_256.0/
            ├── evalreturns_0.npy
            └── trainreturns_0.pkl
```

where '1.50M' and '1' are the values of ```--starting_checkpoint``` and ```--pre_training_seed```, '2' is the value of $\kappa_q$, 'adam' is the actor optimizer chosen for finetuning, '5000' is the number of warmup steps, '0.1' and '0.1' are the standard deviations of the exploration and target noise respectively, and '256.0' is the value by which we divide the actor learning rate when moving from pre-training to finetuning. All these values can be changed at will to test different configurations.

The modified environments have the same ```env_id``` as the original ones. To keep their results separate, use ```--env_tag```: for example, ```--env_tag mod2``` saves the results in ```walker-run-v0_mod2_streamdac_...```.

## Finetuning checkpoints
The `finetuning_checkpoints/` directory contains one subdirectory per finetuning environment, each holding pre-trained models with TD3-norm-SGDC that can be used to run finetuning experiments with SDAC. For the perturbed environments, the pre-training stage has been performed in the original environment.
