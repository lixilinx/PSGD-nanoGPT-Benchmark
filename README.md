# PSGD nanoGPT Benchmark
Benchmarking AdamW, Muon and PSGD on nanoGPT/nanoMoE training.\
AI generated code. 

## Preparing work
* Download the FineWeb-10B shards from Hugging Face. 
* Copy [this PSGD optimizer](https://github.com/lixilinx/psgd_torch/blob/master/simplest_standalone_psgd.py) and save it as psgd.py.

## How each optimizer is tuned

* **AdamW**: ```lr``` 4e-3; ```beta``` (0.9, 0.95); ```wd``` 0.1; grad-norm clip 1.0.\
  Searched {```lr```: 1e-3, 2e-3, 4e-3, 8e-3} x {```wd```: 0.05, 0.1}.
* **Muon**: ```lr``` 0.02; ```wd``` 0.1; Nesterov momentum 0.95; 5 NS steps; torch.optim.Muon default ```adjust_lr_fn```.\
  AdamW on embeddings and LN: ```lr``` 2e-3; ```beta``` (0.9, 0.95), grad-norm clip 1.0.\
  Searched {```lr```: 0.01, 0.02, 0.04} x {```wd```: 0.05, 0.1, 0.2}.
* **PSGD**: ```lr``` 7e-4; Nesterov momentum 0.95; ```preconditioner_max_skew``` = 1; ```wd``` 0.3.\
  Searched {```lr```: 5e-4, 7e-4, 1e-3} x {```grad_clip_max_amps```: (1, 2.5), (1, 5), (2, 10)}.\
  Its ```wd ~ 2e-4/lr```, matching Muon's ```lr*wd```, not searched; searched its ```lr``` around ```lr_muon/sqrt(fan_in)```. 
  
## Benchmarking results

PSGD leads Muon by about 0.06 (AdamW's results lag Muon by similar amount, not shown). 

All the optimizers are compiled and their walltime-per-step is comparable (on my hardware: AdamW 313 ms; Muon 318 ms; PSGD 324 ms). PSGD's walltime can be further reduced without hurting performance by slowly annealing ```preconditioner_update_probability``` to ```1 - beta```. 

![](https://github.com/lixilinx/PSGD-nanoGPT-Benchmark/blob/main/nanogpt.png)

## Rationale of PSGD tunings

We try to match PSGD's settings with Muon's so that preconditioner is the only major change factor. Then it's easy to transfer Muon's tunings to PSGD.  
* ```grad_clip_max_amps```: default (2, 10) is too loose, unstable training. We clamp RMS to 1 to match with AdamW and Muon. Then, (1, 2 ~ 5) performs equally well. For standard normal distribution N(0, 1), element-wise clipping thresholds 2, 2.5 and 3 clamp 5%, 1% and 0.3% numbers, respectively. 
* ```lr```: scaling PSGD preconditioned gradient with ```1/sqrt(fan_in)``` gives the Muon like update. Here, we have ```fan_in``` 512 and 2048, mapping Muon ```lr``` 0.02 to range [4.4e-4, 8.8e-4]. We haven't tried to tune PSGD with scaling ```1/sqrt(fan_in)```. It's a valid idea when ```fan_in``` varies in a large range (only by 4 times in nanoGPT).
* ```max_skew``` and (```lr_preconditioner```, ```betaL```): fixed to 1 and (0.5, 0.9), respectively. As ```beta``` is high, PSGD is whitening a slowly varying momentum matrix. Then, ```lr_preconditioner``` 0.5 is a good choice when ```max_skew``` = 1 as it reduces to the NS iteration (exact for constant matrices).

**A note on the relationship between PSGD's and Muon's ```lr```.** We first multiply PSGD preconditioned matrix gradient with ```sqrt(min(fan_in, fan_out)/(fan_in*fan_out))``` to match its scale with Muon. By default, Muon's output is further scaled by ```sqrt(max(1, fan_out/fan_in))```. Multiplying the two scaling factors gives ```1/sqrt(fan_in)```. Hence, ```lr_psgd ~ lr_muon/sqrt(fan_in)```.   

## Results for a nanoMoE model 

We have tested on a nanoMoE model too. There are only a few differences with the dense model: 8 expert GELU MLPs, each 512 => 1024 => 512 (one GELU MLP 512 => 2048 => 512 for dense); a router selecting top 2 experts per token; switch load-balancing loss with weight 0.01 (reporting the same cross-entropy loss). For Muon, AdamW handles the (8, 512) router MLP matrix. As Muon can only handle 2D tensors, PSGD uses one Kron-product preconditioner for each expert MLP matrix to align with Muon (other versions of PSGD can handle tensors directly). We expect to reduce the ```lr``` for Muon as the gradients become noisier, and increase the ```lr``` for PSGD as gradients become sparser, deviating from the thumb of rule ```lr_psgd ~ lr_muon/sqrt(fan_in)```. We scan a few ```lr``` for each optimizer. Again, PSGD leads Muon by a large margin and the gap keeps enlarging once PSGD has established its preconditioner fitting.        

![](https://github.com/lixilinx/PSGD-nanoGPT-Benchmark/blob/main/moe.png)

## PSGD with kron(dense, dense) preconditioner for nanoGPT

One can set ```max_skew``` to control the complexity of the PSGD preconditioner. With ```max_skew``` 0, PSGD uses kron(diag, diag) preconditioner and behaves like AdamW. With ```max_skew``` 4, PSGD uses kron(dense, dense) preconditioner for the dense nanoGPT model training, except for the word token embedding matrix. For PSGD with ```max_skew``` 4, we take the same tunings as PSGD ```max_skew``` 1 except that ```wd``` 0.1 and ```lr_preconditioner``` 0.2. The following convergence curves show that the kron(dense, dense) preconditioner is much more effective than a single side dense preconditioner.  

![](https://github.com/lixilinx/PSGD-nanoGPT-Benchmark/blob/main/nanogpt_convergence_curves.png)
