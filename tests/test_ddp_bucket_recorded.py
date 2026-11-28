"""One real Day 84 report from the development host, verified on any host.

``RECORDED_REPORT_JSON`` is the canonical file that ``ddp_bucket_cli run``
wrote in a fresh process on 2026-11-28 at 12:51 IST under the shared timing
lock, with torch 2.15.0 on the 11-core arm64 macOS laptop of the lab. The
``uptime`` command printed load averages of 6.13, 11.08 and 14.57 before
the run and 6.67, 10.97 and 14.47 after it, from other jobs. The run is
small: a 1.6 MiB GPT-2, world sizes 1 and 2, caps 1 and 25 MiB, three timed
steps for each point and one round. Its timings are noisy and serve only to
check the verifier on real readings. Nothing here imports torch, and no test
reads the platform of the host that runs it.
"""

import copy
import json

import pytest

from ai_journey.ddp_bucket_analysis import derive_scaling
from ai_journey.ddp_bucket_cli import main
from ai_journey.ddp_bucket_config import config_from_mapping
from ai_journey.ddp_bucket_report import (
    MEASUREMENT_LABEL,
    REPORT_DIGEST_FIELD,
    report_summary,
)
from ai_journey.ddp_bucket_verify import DdpBucketVerificationError, verify_report
from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import seal_report

RECORDED_SHA256 = "4cb0e7c81b51533ac1519d8f8b35bcf96d7606617aae8146f5906158f21466f6"
RECORDED_CONFIG = {
    "schema_version": 1,
    "name": "day-84-recorded",
    "seed": 84,
    "model": {
        "vocab_size": 256,
        "context_length": 8,
        "embedding_dim": 128,
        "head_count": 2,
        "layer_count": 2,
        "layer_norm_epsilon": 1e-05,
        "embedding_dropout": 0.0,
        "attention_dropout": 0.0,
        "residual_dropout": 0.0,
        "activation_function": "gelu_new",
    },
    "check": {
        "world_size": 2,
        "bucket_caps_mb": [None, 1],
        "iterations": 3,
        "max_runtime_seconds": 60,
    },
    "scaling": {
        "world_sizes": [1, 2],
        "bucket_caps_mb": [1, 25],
        "strong_global_batch": 4,
        "weak_per_rank_batch": 2,
        "sequence_length": 8,
        "learning_rate": 0.05,
        "warmup_steps": 3,
        "timed_steps": 3,
        "rounds": 1,
        "allreduce_repeats": 3,
        "max_runtime_seconds": 120,
    },
    "correctness": {
        "world_sizes": [1, 2],
        "steps": 2,
        "global_batch": 4,
        "max_abs_error": 1e-05,
    },
}
# The canonical report of that run, byte for byte.
RECORDED_REPORT_JSON = (
    '{"boundary":{"cpu_processes_gloo_one_host":true,"cuda_used":false,"fsdp_us'
    'ed":false,"gpu_used":false,"host_specific":true,"multi_node":false,"nccl_u'
    'sed":false,"portable_performance_claim":false,"production_claim":false,"rp'
    'c_used":false,"statement":"These are wall-clock timings of CPU processes o'
    "n the one host that made this report, with the gloo backend over loopback,"
    " at the recorded load averages. Each rank ran one torch thread, and all ra"
    "nks shared the host's cores with each other and with other jobs, so the nu"
    "mbers hold that contention. No GPU, CUDA, NCCL, NVLink, InfiniBand or seco"
    "nd host was used. The numbers do not measure or predict GPU, NCCL, multi-n"
    "ode or production DDP performance. The bucket layouts are the layouts that"
    " real DDP built on this host; the simulator restates the torch 2.15.0 rule"
    's and matched every one of them."},"check":{"cases":[{"autograd_ready_orde'
    'r":[7,6,5,4,3,2,1,0],"bucket_cap_mb":null,"construction":[{"dtype":"float3'
    '2","index":0,"parameters":[0,1,2,3,4,5,6,7],"size_bytes":6317120}],"constr'
    'uction_logged_sizes":[6317120],"final":[{"dtype":"float32","index":0,"para'
    'meters":[7,6,5,4],"size_bytes":1066048},{"dtype":"float32","index":1,"para'
    'meters":[3,2,1,0],"size_bytes":5251072}],"find_unused_parameters":false,"l'
    'ogged":{"bucket_cap_bytes":26214400,"bucket_sizes":[6317120],"has_rebuilt_'
    'buckets":true,"ready_order":[7,6,5,4,3,2,1,0],"rebuilt_bucket_sizes":[1066'
    '048,5251072],"rebuilt_per_bucket_param_indices":[[7,6,5,4],[3,2,1,0]]},"mo'
    'del":"mlp","parameters":[{"device":"cpu","dtype":"float32","name":"0.weigh'
    't","nbytes":1048576,"numel":262144},{"device":"cpu","dtype":"float32","nam'
    'e":"0.bias","nbytes":4096,"numel":1024},{"device":"cpu","dtype":"float32",'
    '"name":"2.weight","nbytes":4194304,"numel":1048576},{"device":"cpu","dtype'
    '":"float32","name":"2.bias","nbytes":4096,"numel":1024},{"device":"cpu","d'
    'type":"float32","name":"4.weight","nbytes":1048576,"numel":262144},{"devic'
    'e":"cpu","dtype":"float32","name":"4.bias","nbytes":1024,"numel":256},{"de'
    'vice":"cpu","dtype":"float32","name":"6.weight","nbytes":16384,"numel":409'
    '6},{"device":"cpu","dtype":"float32","name":"6.bias","nbytes":64,"numel":1'
    '6}]},{"autograd_ready_order":[7,6,5,4,3,2,1,0],"bucket_cap_mb":null,"const'
    'ruction":[{"dtype":"float32","index":0,"parameters":[1,2,3,4,5,6,7],"size_'
    'bytes":5268544},{"dtype":"float32","index":1,"parameters":[0],"size_bytes"'
    ':1048576}],"construction_logged_sizes":[5268544,1048576],"final":[{"dtype"'
    ':"float32","index":0,"parameters":[1,2,3,4,5,6,7],"size_bytes":5268544},{"'
    'dtype":"float32","index":1,"parameters":[0],"size_bytes":1048576}],"find_u'
    'nused_parameters":true,"logged":{"bucket_cap_bytes":26214400,"bucket_sizes'
    '":[5268544,1048576],"has_rebuilt_buckets":false,"ready_order":[7,6,5,4,3,2'
    ',1,0],"rebuilt_bucket_sizes":null,"rebuilt_per_bucket_param_indices":null}'
    ',"model":"mlp","parameters":[{"device":"cpu","dtype":"float32","name":"0.w'
    'eight","nbytes":1048576,"numel":262144},{"device":"cpu","dtype":"float32",'
    '"name":"0.bias","nbytes":4096,"numel":1024},{"device":"cpu","dtype":"float'
    '32","name":"2.weight","nbytes":4194304,"numel":1048576},{"device":"cpu","d'
    'type":"float32","name":"2.bias","nbytes":4096,"numel":1024},{"device":"cpu'
    '","dtype":"float32","name":"4.weight","nbytes":1048576,"numel":262144},{"d'
    'evice":"cpu","dtype":"float32","name":"4.bias","nbytes":1024,"numel":256},'
    '{"device":"cpu","dtype":"float32","name":"6.weight","nbytes":16384,"numel"'
    ':4096},{"device":"cpu","dtype":"float32","name":"6.bias","nbytes":64,"nume'
    'l":16}]},{"autograd_ready_order":[7,6,5,4,3,2,1,0],"bucket_cap_mb":1,"cons'
    'truction":[{"dtype":"float32","index":0,"parameters":[0,1,2,3,4,5,6,7],"si'
    'ze_bytes":6317120}],"construction_logged_sizes":[6317120],"final":[{"dtype'
    '":"float32","index":0,"parameters":[7,6,5,4],"size_bytes":1066048},{"dtype'
    '":"float32","index":1,"parameters":[3,2],"size_bytes":4198400},{"dtype":"f'
    'loat32","index":2,"parameters":[1,0],"size_bytes":1052672}],"find_unused_p'
    'arameters":false,"logged":{"bucket_cap_bytes":1048576,"bucket_sizes":[6317'
    '120],"has_rebuilt_buckets":true,"ready_order":[7,6,5,4,3,2,1,0],"rebuilt_b'
    'ucket_sizes":[1066048,4198400,1052672],"rebuilt_per_bucket_param_indices":'
    '[[7,6,5,4],[3,2],[1,0]]},"model":"mlp","parameters":[{"device":"cpu","dtyp'
    'e":"float32","name":"0.weight","nbytes":1048576,"numel":262144},{"device":'
    '"cpu","dtype":"float32","name":"0.bias","nbytes":4096,"numel":1024},{"devi'
    'ce":"cpu","dtype":"float32","name":"2.weight","nbytes":4194304,"numel":104'
    '8576},{"device":"cpu","dtype":"float32","name":"2.bias","nbytes":4096,"num'
    'el":1024},{"device":"cpu","dtype":"float32","name":"4.weight","nbytes":104'
    '8576,"numel":262144},{"device":"cpu","dtype":"float32","name":"4.bias","nb'
    'ytes":1024,"numel":256},{"device":"cpu","dtype":"float32","name":"6.weight'
    '","nbytes":16384,"numel":4096},{"device":"cpu","dtype":"float32","name":"6'
    '.bias","nbytes":64,"numel":16}]},{"autograd_ready_order":[7,6,5,4,3,2,1,0]'
    ',"bucket_cap_mb":1,"construction":[{"dtype":"float32","index":0,"parameter'
    's":[5,6,7],"size_bytes":17472},{"dtype":"float32","index":1,"parameters":['
    '3,4],"size_bytes":1052672},{"dtype":"float32","index":2,"parameters":[1,2]'
    ',"size_bytes":4198400},{"dtype":"float32","index":3,"parameters":[0],"size'
    '_bytes":1048576}],"construction_logged_sizes":[17472,1052672,4198400,10485'
    '76],"final":[{"dtype":"float32","index":0,"parameters":[5,6,7],"size_bytes'
    '":17472},{"dtype":"float32","index":1,"parameters":[3,4],"size_bytes":1052'
    '672},{"dtype":"float32","index":2,"parameters":[1,2],"size_bytes":4198400}'
    ',{"dtype":"float32","index":3,"parameters":[0],"size_bytes":1048576}],"fin'
    'd_unused_parameters":true,"logged":{"bucket_cap_bytes":1048576,"bucket_siz'
    'es":[17472,1052672,4198400,1048576],"has_rebuilt_buckets":false,"ready_ord'
    'er":[7,6,5,4,3,2,1,0],"rebuilt_bucket_sizes":null,"rebuilt_per_bucket_para'
    'm_indices":null},"model":"mlp","parameters":[{"device":"cpu","dtype":"floa'
    't32","name":"0.weight","nbytes":1048576,"numel":262144},{"device":"cpu","d'
    'type":"float32","name":"0.bias","nbytes":4096,"numel":1024},{"device":"cpu'
    '","dtype":"float32","name":"2.weight","nbytes":4194304,"numel":1048576},{"'
    'device":"cpu","dtype":"float32","name":"2.bias","nbytes":4096,"numel":1024'
    '},{"device":"cpu","dtype":"float32","name":"4.weight","nbytes":1048576,"nu'
    'mel":262144},{"device":"cpu","dtype":"float32","name":"4.bias","nbytes":10'
    '24,"numel":256},{"device":"cpu","dtype":"float32","name":"6.weight","nbyte'
    's":16384,"numel":4096},{"device":"cpu","dtype":"float32","name":"6.bias","'
    'nbytes":64,"numel":16}]},{"autograd_ready_order":[7,6,5,4,3,2,1,0],"bucket'
    '_cap_mb":null,"construction":[{"dtype":"float64","index":0,"parameters":[2'
    ',3,6,7],"size_bytes":2232832},{"dtype":"float32","index":1,"parameters":[0'
    ',1,4,5],"size_bytes":1051648}],"construction_logged_sizes":[2232832,105164'
    '8],"final":[{"dtype":"float64","index":0,"parameters":[7,6,3,2],"size_byte'
    's":2232832},{"dtype":"float32","index":1,"parameters":[5,4,1,0],"size_byte'
    's":1051648}],"find_unused_parameters":false,"logged":{"bucket_cap_bytes":2'
    '6214400,"bucket_sizes":[2232832,1051648],"has_rebuilt_buckets":true,"ready'
    '_order":[7,6,5,4,3,2,1,0],"rebuilt_bucket_sizes":[2232832,1051648],"rebuil'
    't_per_bucket_param_indices":[[7,6,3,2],[5,4,1,0]]},"model":"mixed","parame'
    'ters":[{"device":"cpu","dtype":"float32","name":"layers.0.weight","nbytes"'
    ':524288,"numel":131072},{"device":"cpu","dtype":"float32","name":"layers.0'
    '.bias","nbytes":2048,"numel":512},{"device":"cpu","dtype":"float64","name"'
    ':"layers.1.weight","nbytes":2097152,"numel":262144},{"device":"cpu","dtype'
    '":"float64","name":"layers.1.bias","nbytes":4096,"numel":512},{"device":"c'
    'pu","dtype":"float32","name":"layers.2.weight","nbytes":524288,"numel":131'
    '072},{"device":"cpu","dtype":"float32","name":"layers.2.bias","nbytes":102'
    '4,"numel":256},{"device":"cpu","dtype":"float64","name":"layers.3.weight",'
    '"nbytes":131072,"numel":16384},{"device":"cpu","dtype":"float64","name":"l'
    'ayers.3.bias","nbytes":512,"numel":64}]},{"autograd_ready_order":[7,6,5,4,'
    '3,2,1,0],"bucket_cap_mb":null,"construction":[{"dtype":"float32","index":0'
    ',"parameters":[5],"size_bytes":1024},{"dtype":"float64","index":1,"paramet'
    'ers":[3,6,7],"size_bytes":135680},{"dtype":"float64","index":2,"parameters'
    '":[2],"size_bytes":2097152},{"dtype":"float32","index":3,"parameters":[0,1'
    ',4],"size_bytes":1050624}],"construction_logged_sizes":[1024,135680,209715'
    '2,1050624],"final":[{"dtype":"float32","index":0,"parameters":[5],"size_by'
    'tes":1024},{"dtype":"float64","index":1,"parameters":[3,6,7],"size_bytes":'
    '135680},{"dtype":"float64","index":2,"parameters":[2],"size_bytes":2097152'
    '},{"dtype":"float32","index":3,"parameters":[0,1,4],"size_bytes":1050624}]'
    ',"find_unused_parameters":true,"logged":{"bucket_cap_bytes":26214400,"buck'
    'et_sizes":[1024,135680,2097152,1050624],"has_rebuilt_buckets":false,"ready'
    '_order":[7,6,5,4,3,2,1,0],"rebuilt_bucket_sizes":null,"rebuilt_per_bucket_'
    'param_indices":null},"model":"mixed","parameters":[{"device":"cpu","dtype"'
    ':"float32","name":"layers.0.weight","nbytes":524288,"numel":131072},{"devi'
    'ce":"cpu","dtype":"float32","name":"layers.0.bias","nbytes":2048,"numel":5'
    '12},{"device":"cpu","dtype":"float64","name":"layers.1.weight","nbytes":20'
    '97152,"numel":262144},{"device":"cpu","dtype":"float64","name":"layers.1.b'
    'ias","nbytes":4096,"numel":512},{"device":"cpu","dtype":"float32","name":"'
    'layers.2.weight","nbytes":524288,"numel":131072},{"device":"cpu","dtype":"'
    'float32","name":"layers.2.bias","nbytes":1024,"numel":256},{"device":"cpu"'
    ',"dtype":"float64","name":"layers.3.weight","nbytes":131072,"numel":16384}'
    ',{"device":"cpu","dtype":"float64","name":"layers.3.bias","nbytes":512,"nu'
    'mel":64}]},{"autograd_ready_order":[7,6,5,4,3,2,1,0],"bucket_cap_mb":1,"co'
    'nstruction":[{"dtype":"float64","index":0,"parameters":[2,3,6,7],"size_byt'
    'es":2232832},{"dtype":"float32","index":1,"parameters":[0,1,4,5],"size_byt'
    'es":1051648}],"construction_logged_sizes":[2232832,1051648],"final":[{"dty'
    'pe":"float64","index":0,"parameters":[7,6,3,2],"size_bytes":2232832},{"dty'
    'pe":"float32","index":1,"parameters":[5,4,1,0],"size_bytes":1051648}],"fin'
    'd_unused_parameters":false,"logged":{"bucket_cap_bytes":1048576,"bucket_si'
    'zes":[2232832,1051648],"has_rebuilt_buckets":true,"ready_order":[7,6,5,4,3'
    ',2,1,0],"rebuilt_bucket_sizes":[2232832,1051648],"rebuilt_per_bucket_param'
    '_indices":[[7,6,3,2],[5,4,1,0]]},"model":"mixed","parameters":[{"device":"'
    'cpu","dtype":"float32","name":"layers.0.weight","nbytes":524288,"numel":13'
    '1072},{"device":"cpu","dtype":"float32","name":"layers.0.bias","nbytes":20'
    '48,"numel":512},{"device":"cpu","dtype":"float64","name":"layers.1.weight"'
    ',"nbytes":2097152,"numel":262144},{"device":"cpu","dtype":"float64","name"'
    ':"layers.1.bias","nbytes":4096,"numel":512},{"device":"cpu","dtype":"float'
    '32","name":"layers.2.weight","nbytes":524288,"numel":131072},{"device":"cp'
    'u","dtype":"float32","name":"layers.2.bias","nbytes":1024,"numel":256},{"d'
    'evice":"cpu","dtype":"float64","name":"layers.3.weight","nbytes":131072,"n'
    'umel":16384},{"device":"cpu","dtype":"float64","name":"layers.3.bias","nby'
    'tes":512,"numel":64}]},{"autograd_ready_order":[7,6,5,4,3,2,1,0],"bucket_c'
    'ap_mb":1,"construction":[{"dtype":"float32","index":0,"parameters":[5],"si'
    'ze_bytes":1024},{"dtype":"float64","index":1,"parameters":[3,6,7],"size_by'
    'tes":135680},{"dtype":"float64","index":2,"parameters":[2],"size_bytes":20'
    '97152},{"dtype":"float32","index":3,"parameters":[0,1,4],"size_bytes":1050'
    '624}],"construction_logged_sizes":[1024,135680,2097152,1050624],"final":[{'
    '"dtype":"float32","index":0,"parameters":[5],"size_bytes":1024},{"dtype":"'
    'float64","index":1,"parameters":[3,6,7],"size_bytes":135680},{"dtype":"flo'
    'at64","index":2,"parameters":[2],"size_bytes":2097152},{"dtype":"float32",'
    '"index":3,"parameters":[0,1,4],"size_bytes":1050624}],"find_unused_paramet'
    'ers":true,"logged":{"bucket_cap_bytes":1048576,"bucket_sizes":[1024,135680'
    ',2097152,1050624],"has_rebuilt_buckets":false,"ready_order":[7,6,5,4,3,2,1'
    ',0],"rebuilt_bucket_sizes":null,"rebuilt_per_bucket_param_indices":null},"'
    'model":"mixed","parameters":[{"device":"cpu","dtype":"float32","name":"lay'
    'ers.0.weight","nbytes":524288,"numel":131072},{"device":"cpu","dtype":"flo'
    'at32","name":"layers.0.bias","nbytes":2048,"numel":512},{"device":"cpu","d'
    'type":"float64","name":"layers.1.weight","nbytes":2097152,"numel":262144},'
    '{"device":"cpu","dtype":"float64","name":"layers.1.bias","nbytes":4096,"nu'
    'mel":512},{"device":"cpu","dtype":"float32","name":"layers.2.weight","nbyt'
    'es":524288,"numel":131072},{"device":"cpu","dtype":"float32","name":"layer'
    's.2.bias","nbytes":1024,"numel":256},{"device":"cpu","dtype":"float64","na'
    'me":"layers.3.weight","nbytes":131072,"numel":16384},{"device":"cpu","dtyp'
    'e":"float64","name":"layers.3.bias","nbytes":512,"numel":64}]},{"autograd_'
    'ready_order":[26,27,25,24,23,22,20,21,19,18,17,16,14,15,13,12,11,10,8,9,7,'
    '6,5,4,2,3,1,0],"bucket_cap_mb":null,"construction":[{"dtype":"float32","in'
    'dex":0,"parameters":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,'
    '21,22,23,24,25,26,27],"size_bytes":1722368}],"construction_logged_sizes":['
    '1722368],"final":[{"dtype":"float32","index":0,"parameters":[26,27,25,24,2'
    '3,22,20,21,19,18,17,16,14,15,13,12],"size_bytes":1056768},{"dtype":"float3'
    '2","index":1,"parameters":[11,10,8,9,7,6,5,4,2,3,1,0],"size_bytes":665600}'
    '],"find_unused_parameters":false,"logged":{"bucket_cap_bytes":26214400,"bu'
    'cket_sizes":[1722368],"has_rebuilt_buckets":true,"ready_order":[26,27,25,2'
    '4,23,22,20,21,19,18,17,16,14,15,13,12,11,10,8,9,7,6,5,4,2,3,1,0],"rebuilt_'
    'bucket_sizes":[1056768,665600],"rebuilt_per_bucket_param_indices":[[26,27,'
    '25,24,23,22,20,21,19,18,17,16,14,15,13,12],[11,10,8,9,7,6,5,4,2,3,1,0]]},"'
    'model":"gpt2","parameters":[{"device":"cpu","dtype":"float32","name":"wte.'
    'weight","nbytes":131072,"numel":32768},{"device":"cpu","dtype":"float32","'
    'name":"wpe.weight","nbytes":4096,"numel":1024},{"device":"cpu","dtype":"fl'
    'oat32","name":"h.0.ln_1.weight","nbytes":512,"numel":128},{"device":"cpu",'
    '"dtype":"float32","name":"h.0.ln_1.bias","nbytes":512,"numel":128},{"devic'
    'e":"cpu","dtype":"float32","name":"h.0.attn.c_attn.weight","nbytes":196608'
    ',"numel":49152},{"device":"cpu","dtype":"float32","name":"h.0.attn.c_attn.'
    'bias","nbytes":1536,"numel":384},{"device":"cpu","dtype":"float32","name":'
    '"h.0.attn.c_proj.weight","nbytes":65536,"numel":16384},{"device":"cpu","dt'
    'ype":"float32","name":"h.0.attn.c_proj.bias","nbytes":512,"numel":128},{"d'
    'evice":"cpu","dtype":"float32","name":"h.0.ln_2.weight","nbytes":512,"nume'
    'l":128},{"device":"cpu","dtype":"float32","name":"h.0.ln_2.bias","nbytes":'
    '512,"numel":128},{"device":"cpu","dtype":"float32","name":"h.0.mlp.c_fc.we'
    'ight","nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32","na'
    'me":"h.0.mlp.c_fc.bias","nbytes":2048,"numel":512},{"device":"cpu","dtype"'
    ':"float32","name":"h.0.mlp.c_proj.weight","nbytes":262144,"numel":65536},{'
    '"device":"cpu","dtype":"float32","name":"h.0.mlp.c_proj.bias","nbytes":512'
    ',"numel":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_1.weight","'
    'nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_'
    '1.bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","name"'
    ':"h.1.attn.c_attn.weight","nbytes":196608,"numel":49152},{"device":"cpu","'
    'dtype":"float32","name":"h.1.attn.c_attn.bias","nbytes":1536,"numel":384},'
    '{"device":"cpu","dtype":"float32","name":"h.1.attn.c_proj.weight","nbytes"'
    ':65536,"numel":16384},{"device":"cpu","dtype":"float32","name":"h.1.attn.c'
    '_proj.bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","n'
    'ame":"h.1.ln_2.weight","nbytes":512,"numel":128},{"device":"cpu","dtype":"'
    'float32","name":"h.1.ln_2.bias","nbytes":512,"numel":128},{"device":"cpu",'
    '"dtype":"float32","name":"h.1.mlp.c_fc.weight","nbytes":262144,"numel":655'
    '36},{"device":"cpu","dtype":"float32","name":"h.1.mlp.c_fc.bias","nbytes":'
    '2048,"numel":512},{"device":"cpu","dtype":"float32","name":"h.1.mlp.c_proj'
    '.weight","nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32",'
    '"name":"h.1.mlp.c_proj.bias","nbytes":512,"numel":128},{"device":"cpu","dt'
    'ype":"float32","name":"ln_f.weight","nbytes":512,"numel":128},{"device":"c'
    'pu","dtype":"float32","name":"ln_f.bias","nbytes":512,"numel":128}]},{"aut'
    'ograd_ready_order":[26,27,25,24,23,22,20,21,19,18,17,16,14,15,13,12,11,10,'
    '8,9,7,6,5,4,2,3,1,0],"bucket_cap_mb":null,"construction":[{"dtype":"float3'
    '2","index":0,"parameters":[17,18,19,20,21,22,23,24,25,26,27],"size_bytes":'
    '596480},{"dtype":"float32","index":1,"parameters":[0,1,2,3,4,5,6,7,8,9,10,'
    '11,12,13,14,15,16],"size_bytes":1125888}],"construction_logged_sizes":[596'
    '480,1125888],"final":[{"dtype":"float32","index":0,"parameters":[17,18,19,'
    '20,21,22,23,24,25,26,27],"size_bytes":596480},{"dtype":"float32","index":1'
    ',"parameters":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16],"size_bytes":1125'
    '888}],"find_unused_parameters":true,"logged":{"bucket_cap_bytes":26214400,'
    '"bucket_sizes":[596480,1125888],"has_rebuilt_buckets":false,"ready_order":'
    "[26,27,25,24,23,22,20,21,19,18,17,16,14,15,13,12,11,10,8,9,7,6,5,4,2,3,1,0"
    '],"rebuilt_bucket_sizes":null,"rebuilt_per_bucket_param_indices":null},"mo'
    'del":"gpt2","parameters":[{"device":"cpu","dtype":"float32","name":"wte.we'
    'ight","nbytes":131072,"numel":32768},{"device":"cpu","dtype":"float32","na'
    'me":"wpe.weight","nbytes":4096,"numel":1024},{"device":"cpu","dtype":"floa'
    't32","name":"h.0.ln_1.weight","nbytes":512,"numel":128},{"device":"cpu","d'
    'type":"float32","name":"h.0.ln_1.bias","nbytes":512,"numel":128},{"device"'
    ':"cpu","dtype":"float32","name":"h.0.attn.c_attn.weight","nbytes":196608,"'
    'numel":49152},{"device":"cpu","dtype":"float32","name":"h.0.attn.c_attn.bi'
    'as","nbytes":1536,"numel":384},{"device":"cpu","dtype":"float32","name":"h'
    '.0.attn.c_proj.weight","nbytes":65536,"numel":16384},{"device":"cpu","dtyp'
    'e":"float32","name":"h.0.attn.c_proj.bias","nbytes":512,"numel":128},{"dev'
    'ice":"cpu","dtype":"float32","name":"h.0.ln_2.weight","nbytes":512,"numel"'
    ':128},{"device":"cpu","dtype":"float32","name":"h.0.ln_2.bias","nbytes":51'
    '2,"numel":128},{"device":"cpu","dtype":"float32","name":"h.0.mlp.c_fc.weig'
    'ht","nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32","name'
    '":"h.0.mlp.c_fc.bias","nbytes":2048,"numel":512},{"device":"cpu","dtype":"'
    'float32","name":"h.0.mlp.c_proj.weight","nbytes":262144,"numel":65536},{"d'
    'evice":"cpu","dtype":"float32","name":"h.0.mlp.c_proj.bias","nbytes":512,"'
    'numel":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_1.weight","nb'
    'ytes":512,"numel":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_1.'
    'bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","name":"'
    'h.1.attn.c_attn.weight","nbytes":196608,"numel":49152},{"device":"cpu","dt'
    'ype":"float32","name":"h.1.attn.c_attn.bias","nbytes":1536,"numel":384},{"'
    'device":"cpu","dtype":"float32","name":"h.1.attn.c_proj.weight","nbytes":6'
    '5536,"numel":16384},{"device":"cpu","dtype":"float32","name":"h.1.attn.c_p'
    'roj.bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","nam'
    'e":"h.1.ln_2.weight","nbytes":512,"numel":128},{"device":"cpu","dtype":"fl'
    'oat32","name":"h.1.ln_2.bias","nbytes":512,"numel":128},{"device":"cpu","d'
    'type":"float32","name":"h.1.mlp.c_fc.weight","nbytes":262144,"numel":65536'
    '},{"device":"cpu","dtype":"float32","name":"h.1.mlp.c_fc.bias","nbytes":20'
    '48,"numel":512},{"device":"cpu","dtype":"float32","name":"h.1.mlp.c_proj.w'
    'eight","nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32","n'
    'ame":"h.1.mlp.c_proj.bias","nbytes":512,"numel":128},{"device":"cpu","dtyp'
    'e":"float32","name":"ln_f.weight","nbytes":512,"numel":128},{"device":"cpu'
    '","dtype":"float32","name":"ln_f.bias","nbytes":512,"numel":128}]},{"autog'
    'rad_ready_order":[26,27,25,24,23,22,20,21,19,18,17,16,14,15,13,12,11,10,8,'
    '9,7,6,5,4,2,3,1,0],"bucket_cap_mb":1,"construction":[{"dtype":"float32","i'
    'ndex":0,"parameters":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20'
    ',21,22,23,24,25,26,27],"size_bytes":1722368}],"construction_logged_sizes":'
    '[1722368],"final":[{"dtype":"float32","index":0,"parameters":[26,27,25,24,'
    '23,22,20,21,19,18,17,16,14,15,13,12],"size_bytes":1056768},{"dtype":"float'
    '32","index":1,"parameters":[11,10,8,9,7,6,5,4,2,3,1,0],"size_bytes":665600'
    '}],"find_unused_parameters":false,"logged":{"bucket_cap_bytes":1048576,"bu'
    'cket_sizes":[1722368],"has_rebuilt_buckets":true,"ready_order":[26,27,25,2'
    '4,23,22,20,21,19,18,17,16,14,15,13,12,11,10,8,9,7,6,5,4,2,3,1,0],"rebuilt_'
    'bucket_sizes":[1056768,665600],"rebuilt_per_bucket_param_indices":[[26,27,'
    '25,24,23,22,20,21,19,18,17,16,14,15,13,12],[11,10,8,9,7,6,5,4,2,3,1,0]]},"'
    'model":"gpt2","parameters":[{"device":"cpu","dtype":"float32","name":"wte.'
    'weight","nbytes":131072,"numel":32768},{"device":"cpu","dtype":"float32","'
    'name":"wpe.weight","nbytes":4096,"numel":1024},{"device":"cpu","dtype":"fl'
    'oat32","name":"h.0.ln_1.weight","nbytes":512,"numel":128},{"device":"cpu",'
    '"dtype":"float32","name":"h.0.ln_1.bias","nbytes":512,"numel":128},{"devic'
    'e":"cpu","dtype":"float32","name":"h.0.attn.c_attn.weight","nbytes":196608'
    ',"numel":49152},{"device":"cpu","dtype":"float32","name":"h.0.attn.c_attn.'
    'bias","nbytes":1536,"numel":384},{"device":"cpu","dtype":"float32","name":'
    '"h.0.attn.c_proj.weight","nbytes":65536,"numel":16384},{"device":"cpu","dt'
    'ype":"float32","name":"h.0.attn.c_proj.bias","nbytes":512,"numel":128},{"d'
    'evice":"cpu","dtype":"float32","name":"h.0.ln_2.weight","nbytes":512,"nume'
    'l":128},{"device":"cpu","dtype":"float32","name":"h.0.ln_2.bias","nbytes":'
    '512,"numel":128},{"device":"cpu","dtype":"float32","name":"h.0.mlp.c_fc.we'
    'ight","nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32","na'
    'me":"h.0.mlp.c_fc.bias","nbytes":2048,"numel":512},{"device":"cpu","dtype"'
    ':"float32","name":"h.0.mlp.c_proj.weight","nbytes":262144,"numel":65536},{'
    '"device":"cpu","dtype":"float32","name":"h.0.mlp.c_proj.bias","nbytes":512'
    ',"numel":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_1.weight","'
    'nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_'
    '1.bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","name"'
    ':"h.1.attn.c_attn.weight","nbytes":196608,"numel":49152},{"device":"cpu","'
    'dtype":"float32","name":"h.1.attn.c_attn.bias","nbytes":1536,"numel":384},'
    '{"device":"cpu","dtype":"float32","name":"h.1.attn.c_proj.weight","nbytes"'
    ':65536,"numel":16384},{"device":"cpu","dtype":"float32","name":"h.1.attn.c'
    '_proj.bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","n'
    'ame":"h.1.ln_2.weight","nbytes":512,"numel":128},{"device":"cpu","dtype":"'
    'float32","name":"h.1.ln_2.bias","nbytes":512,"numel":128},{"device":"cpu",'
    '"dtype":"float32","name":"h.1.mlp.c_fc.weight","nbytes":262144,"numel":655'
    '36},{"device":"cpu","dtype":"float32","name":"h.1.mlp.c_fc.bias","nbytes":'
    '2048,"numel":512},{"device":"cpu","dtype":"float32","name":"h.1.mlp.c_proj'
    '.weight","nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32",'
    '"name":"h.1.mlp.c_proj.bias","nbytes":512,"numel":128},{"device":"cpu","dt'
    'ype":"float32","name":"ln_f.weight","nbytes":512,"numel":128},{"device":"c'
    'pu","dtype":"float32","name":"ln_f.bias","nbytes":512,"numel":128}]},{"aut'
    'ograd_ready_order":[26,27,25,24,23,22,20,21,19,18,17,16,14,15,13,12,11,10,'
    '8,9,7,6,5,4,2,3,1,0],"bucket_cap_mb":1,"construction":[{"dtype":"float32",'
    '"index":0,"parameters":[17,18,19,20,21,22,23,24,25,26,27],"size_bytes":596'
    '480},{"dtype":"float32","index":1,"parameters":[0,1,2,3,4,5,6,7,8,9,10,11,'
    '12,13,14,15,16],"size_bytes":1125888}],"construction_logged_sizes":[596480'
    ',1125888],"final":[{"dtype":"float32","index":0,"parameters":[17,18,19,20,'
    '21,22,23,24,25,26,27],"size_bytes":596480},{"dtype":"float32","index":1,"p'
    'arameters":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16],"size_bytes":1125888'
    '}],"find_unused_parameters":true,"logged":{"bucket_cap_bytes":1048576,"buc'
    'ket_sizes":[596480,1125888],"has_rebuilt_buckets":false,"ready_order":[26,'
    '27,25,24,23,22,20,21,19,18,17,16,14,15,13,12,11,10,8,9,7,6,5,4,2,3,1,0],"r'
    'ebuilt_bucket_sizes":null,"rebuilt_per_bucket_param_indices":null},"model"'
    ':"gpt2","parameters":[{"device":"cpu","dtype":"float32","name":"wte.weight'
    '","nbytes":131072,"numel":32768},{"device":"cpu","dtype":"float32","name":'
    '"wpe.weight","nbytes":4096,"numel":1024},{"device":"cpu","dtype":"float32"'
    ',"name":"h.0.ln_1.weight","nbytes":512,"numel":128},{"device":"cpu","dtype'
    '":"float32","name":"h.0.ln_1.bias","nbytes":512,"numel":128},{"device":"cp'
    'u","dtype":"float32","name":"h.0.attn.c_attn.weight","nbytes":196608,"nume'
    'l":49152},{"device":"cpu","dtype":"float32","name":"h.0.attn.c_attn.bias",'
    '"nbytes":1536,"numel":384},{"device":"cpu","dtype":"float32","name":"h.0.a'
    'ttn.c_proj.weight","nbytes":65536,"numel":16384},{"device":"cpu","dtype":"'
    'float32","name":"h.0.attn.c_proj.bias","nbytes":512,"numel":128},{"device"'
    ':"cpu","dtype":"float32","name":"h.0.ln_2.weight","nbytes":512,"numel":128'
    '},{"device":"cpu","dtype":"float32","name":"h.0.ln_2.bias","nbytes":512,"n'
    'umel":128},{"device":"cpu","dtype":"float32","name":"h.0.mlp.c_fc.weight",'
    '"nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32","name":"h'
    '.0.mlp.c_fc.bias","nbytes":2048,"numel":512},{"device":"cpu","dtype":"floa'
    't32","name":"h.0.mlp.c_proj.weight","nbytes":262144,"numel":65536},{"devic'
    'e":"cpu","dtype":"float32","name":"h.0.mlp.c_proj.bias","nbytes":512,"nume'
    'l":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_1.weight","nbytes'
    '":512,"numel":128},{"device":"cpu","dtype":"float32","name":"h.1.ln_1.bias'
    '","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","name":"h.1.'
    'attn.c_attn.weight","nbytes":196608,"numel":49152},{"device":"cpu","dtype"'
    ':"float32","name":"h.1.attn.c_attn.bias","nbytes":1536,"numel":384},{"devi'
    'ce":"cpu","dtype":"float32","name":"h.1.attn.c_proj.weight","nbytes":65536'
    ',"numel":16384},{"device":"cpu","dtype":"float32","name":"h.1.attn.c_proj.'
    'bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"float32","name":"'
    'h.1.ln_2.weight","nbytes":512,"numel":128},{"device":"cpu","dtype":"float3'
    '2","name":"h.1.ln_2.bias","nbytes":512,"numel":128},{"device":"cpu","dtype'
    '":"float32","name":"h.1.mlp.c_fc.weight","nbytes":262144,"numel":65536},{"'
    'device":"cpu","dtype":"float32","name":"h.1.mlp.c_fc.bias","nbytes":2048,"'
    'numel":512},{"device":"cpu","dtype":"float32","name":"h.1.mlp.c_proj.weigh'
    't","nbytes":262144,"numel":65536},{"device":"cpu","dtype":"float32","name"'
    ':"h.1.mlp.c_proj.bias","nbytes":512,"numel":128},{"device":"cpu","dtype":"'
    'float32","name":"ln_f.weight","nbytes":512,"numel":128},{"device":"cpu","d'
    'type":"float32","name":"ln_f.bias","nbytes":512,"numel":128}]}],"compariso'
    'ns":[{"bucket_cap_mb":null,"checks":{"construction_matches":true,"final_ma'
    'tches":true,"logger_matches":true,"parameters_are_analytic":true,"ready_or'
    'ders_agree":true},"exact":true,"final_bucket_count":2,"find_unused_paramet'
    'ers":false,"first_bucket_bytes":1066048,"model":"mlp","ready_order_is_reve'
    'rse_registration":true,"textbook_final_matches":true},{"bucket_cap_mb":nul'
    'l,"checks":{"construction_matches":true,"final_matches":true,"logger_match'
    'es":true,"parameters_are_analytic":true,"ready_orders_agree":true},"exact"'
    ':true,"final_bucket_count":2,"find_unused_parameters":true,"first_bucket_b'
    'ytes":5268544,"model":"mlp","ready_order_is_reverse_registration":true,"te'
    'xtbook_final_matches":true},{"bucket_cap_mb":1,"checks":{"construction_mat'
    'ches":true,"final_matches":true,"logger_matches":true,"parameters_are_anal'
    'ytic":true,"ready_orders_agree":true},"exact":true,"final_bucket_count":3,'
    '"find_unused_parameters":false,"first_bucket_bytes":1066048,"model":"mlp",'
    '"ready_order_is_reverse_registration":true,"textbook_final_matches":true},'
    '{"bucket_cap_mb":1,"checks":{"construction_matches":true,"final_matches":t'
    'rue,"logger_matches":true,"parameters_are_analytic":true,"ready_orders_agr'
    'ee":true},"exact":true,"final_bucket_count":4,"find_unused_parameters":tru'
    'e,"first_bucket_bytes":17472,"model":"mlp","ready_order_is_reverse_registr'
    'ation":true,"textbook_final_matches":true},{"bucket_cap_mb":null,"checks":'
    '{"construction_matches":true,"final_matches":true,"logger_matches":true,"p'
    'arameters_are_analytic":true,"ready_orders_agree":true},"exact":true,"fina'
    'l_bucket_count":2,"find_unused_parameters":false,"first_bucket_bytes":2232'
    '832,"model":"mixed","ready_order_is_reverse_registration":true,"textbook_f'
    'inal_matches":true},{"bucket_cap_mb":null,"checks":{"construction_matches"'
    ':true,"final_matches":true,"logger_matches":true,"parameters_are_analytic"'
    ':true,"ready_orders_agree":true},"exact":true,"final_bucket_count":4,"find'
    '_unused_parameters":true,"first_bucket_bytes":1024,"model":"mixed","ready_'
    'order_is_reverse_registration":true,"textbook_final_matches":true},{"bucke'
    't_cap_mb":1,"checks":{"construction_matches":true,"final_matches":true,"lo'
    'gger_matches":true,"parameters_are_analytic":true,"ready_orders_agree":tru'
    'e},"exact":true,"final_bucket_count":2,"find_unused_parameters":false,"fir'
    'st_bucket_bytes":2232832,"model":"mixed","ready_order_is_reverse_registrat'
    'ion":true,"textbook_final_matches":true},{"bucket_cap_mb":1,"checks":{"con'
    'struction_matches":true,"final_matches":true,"logger_matches":true,"parame'
    'ters_are_analytic":true,"ready_orders_agree":true},"exact":true,"final_buc'
    'ket_count":4,"find_unused_parameters":true,"first_bucket_bytes":1024,"mode'
    'l":"mixed","ready_order_is_reverse_registration":true,"textbook_final_matc'
    'hes":true},{"bucket_cap_mb":null,"checks":{"construction_matches":true,"fi'
    'nal_matches":true,"logger_matches":true,"parameters_are_analytic":true,"re'
    'ady_orders_agree":true},"exact":true,"final_bucket_count":2,"find_unused_p'
    'arameters":false,"first_bucket_bytes":1056768,"model":"gpt2","ready_order_'
    'is_reverse_registration":false,"textbook_final_matches":false},{"bucket_ca'
    'p_mb":null,"checks":{"construction_matches":true,"final_matches":true,"log'
    'ger_matches":true,"parameters_are_analytic":true,"ready_orders_agree":true'
    '},"exact":true,"final_bucket_count":2,"find_unused_parameters":true,"first'
    '_bucket_bytes":596480,"model":"gpt2","ready_order_is_reverse_registration"'
    ':false,"textbook_final_matches":true},{"bucket_cap_mb":1,"checks":{"constr'
    'uction_matches":true,"final_matches":true,"logger_matches":true,"parameter'
    's_are_analytic":true,"ready_orders_agree":true},"exact":true,"final_bucket'
    '_count":2,"find_unused_parameters":false,"first_bucket_bytes":1056768,"mod'
    'el":"gpt2","ready_order_is_reverse_registration":false,"textbook_final_mat'
    'ches":false},{"bucket_cap_mb":1,"checks":{"construction_matches":true,"fin'
    'al_matches":true,"logger_matches":true,"parameters_are_analytic":true,"rea'
    'dy_orders_agree":true},"exact":true,"final_bucket_count":2,"find_unused_pa'
    'rameters":true,"first_bucket_bytes":596480,"model":"gpt2","ready_order_is_'
    'reverse_registration":false,"textbook_final_matches":true}],"summary":{"ca'
    'ses":12,"exact_cases":12,"models":["gpt2","mixed","mlp"],"ready_order_not_'
    'reverse_registration":["gpt2"],"textbook_final_mismatches":2},"torch_versi'
    'on":"2.15.0","world_size":2},"config":{"check":{"bucket_caps_mb":[null,1],'
    '"iterations":3,"max_runtime_seconds":60,"world_size":2},"correctness":{"gl'
    'obal_batch":4,"max_abs_error":1e-05,"steps":2,"world_sizes":[1,2]},"model"'
    ':{"activation_function":"gelu_new","attention_dropout":0.0,"context_length'
    '":8,"embedding_dim":128,"embedding_dropout":0.0,"head_count":2,"layer_coun'
    't":2,"layer_norm_epsilon":1e-05,"residual_dropout":0.0,"vocab_size":256},"'
    'name":"day-84-recorded","scaling":{"allreduce_repeats":3,"bucket_caps_mb":'
    '[1,25],"learning_rate":0.05,"max_runtime_seconds":120,"rounds":1,"sequence'
    '_length":8,"strong_global_batch":4,"timed_steps":3,"warmup_steps":3,"weak_'
    'per_rank_batch":2,"world_sizes":[1,2]},"schema_version":1,"seed":84},"conf'
    'ig_sha256":"4b1d32312d838024ac1a6cdc0bf7700c79eaa58ad3241c171e7061e47db555'
    'e8","environment":{"backend":"gloo","device":"cpu","logical_cpus":11,"plat'
    'form_machine":"arm64","platform_system":"Darwin","python_implementation":"'
    'CPython","python_version":"3.11.14","torch_threads_per_rank":1,"torch_vers'
    'ion":"2.15.0"},"host_load":{"after":[6.673828125,10.96533203125,14.46875],'
    '"before":[6.36181640625,11.05029296875,14.5400390625],"source":"os.getload'
    "avg(): the 1, 5 and 15 minute load averages that uptime prints, read befor"
    'e the layout check, after the last launch and around each launch"},"kind":'
    '"ddp_gradient_bucketing","label":"cpu_gloo_measurement","measured":true,"n'
    'ot_recomputed":["the raw samples of every rank: checked for form, count an'
    'd sign only","the bucket layouts, ready orders and logger fields that torc'
    'h reported: checked against the simulator, not observed again","the correc'
    "tness errors, update sizes and fingerprints: checked for agreement and aga"
    'inst the bound, not recomputed","the load averages, the torch version and '
    'the host environment: checked for form only"],"percentile_method":"nearest'
    " rank: sorted samples[ceil(p * n / 100) - 1] for p in 25, 50 and 75; media"
    'n is p50 and IQR is p75 - p25; no interpolation","recomputed":["the config'
    ', its digest and the plan order of every launch and point","every simulato'
    "r prediction and every check comparison, from the recorded parameter lists"
    ' and ready orders","the analytic parameter list of each check model and of'
    ' the sweep model","every step, compute, part, spread and all-reduce summar'
    "y, every exposed and hidden communication time, rate, efficiency and share"
    ', from the raw samples","the correctness agreement of the ranks and the de'
    'clared bound","the summary and the SHA-256 seal"],"report_sha256":"4cb0e7c'
    '81b51533ac1519d8f8b35bcf96d7606617aae8146f5906158f21466f6","scaling":{"all'
    'reduce_full":[{"count":3,"gb_per_second":87.763974522293,"gradient_bytes":'
    '1722368,"iqr_ns":7917,"max_ns":24083,"median_ns":19625,"min_ns":16166,"p25'
    '_ns":16166,"p75_ns":24083,"world_size":1},{"count":3,"gb_per_second":0.955'
    '5879688218653,"gradient_bytes":1722368,"iqr_ns":467542,"max_ns":1835042,"m'
    'edian_ns":1802417,"min_ns":1367500,"p25_ns":1367500,"p75_ns":1835042,"worl'
    'd_size":2}],"correctness":[{"bucket_cap_mb":1,"ddp_sha256":"b1468c1196b05e'
    'd800c06071ccad6c38bd848ea13360cd73335b4536d9491092","global_batch":4,"init'
    'ial_sha256":"0bdd0bd3b3ba6c13e4cc704ed614b0d3cc31569cf5ee592a9a1c73b244a78'
    '546","max_abs_error":1.1920928955078125e-07,"max_abs_parameter":4.15112352'
    '3712158,"max_abs_update":0.12697356939315796,"reference_sha256":"9cd754983'
    '1e1bfb9ccd184b180ad43b79449e86b53e05afe1334b7eaede7ec86","rows_per_rank":4'
    ',"steps":2,"world_size":1},{"bucket_cap_mb":1,"ddp_sha256":"bd71e8cf207d3d'
    '129431e798356db2b0c625e800de9583171f7e0e9c83b77a0e","global_batch":4,"init'
    'ial_sha256":"0bdd0bd3b3ba6c13e4cc704ed614b0d3cc31569cf5ee592a9a1c73b244a78'
    '546","max_abs_error":1.1920928955078125e-07,"max_abs_parameter":4.15112352'
    '3712158,"max_abs_update":0.12697356939315796,"reference_sha256":"9cd754983'
    '1e1bfb9ccd184b180ad43b79449e86b53e05afe1334b7eaede7ec86","rows_per_rank":2'
    ',"steps":2,"world_size":2}],"efficiency":[{"bucket_cap_mb":1,"communicatio'
    'n_share":0.025606431442608307,"compute_inflation":1.0,"compute_share":0.97'
    '43935685573917,"efficiency":1.0,"ideal_tn_ns":1399375.0,"mode":"strong","t'
    '1_ns":1399375,"throughput_ratio":1.0,"tn_ns":1399375,"world_size":1},{"buc'
    'ket_cap_mb":1,"communication_share":2.0437695399732023,"compute_inflation"'
    ':2.287730044252396,"compute_share":2.2291494417150512,"efficiency":0.23403'
    '2052628551,"ideal_tn_ns":699687.5,"mode":"strong","t1_ns":1399375,"through'
    'put_ratio":0.468064105257102,"tn_ns":2989708,"world_size":2},{"bucket_cap_'
    'mb":25,"communication_share":0.024961489960228928,"compute_inflation":1.0,'
    '"compute_share":0.975038510039771,"efficiency":1.0,"ideal_tn_ns":1288625.0'
    ',"mode":"strong","t1_ns":1288625,"throughput_ratio":1.0,"tn_ns":1288625,"w'
    'orld_size":1},{"bucket_cap_mb":25,"communication_share":2.8222593850033952'
    ',"compute_inflation":2.370285063022351,"compute_share":2.311119216218838,"'
    'efficiency":0.1948034769463341,"ideal_tn_ns":644312.5,"mode":"strong","t1_'
    'ns":1288625,"throughput_ratio":0.3896069538926682,"tn_ns":3307500,"world_s'
    'ize":2},{"bucket_cap_mb":1,"communication_share":0.2065842735761646,"compu'
    'te_inflation":1.0,"compute_share":0.7934157264238354,"efficiency":1.0,"ide'
    'al_tn_ns":1217416.0,"mode":"weak","t1_ns":1217416,"throughput_ratio":1.0,"'
    'tn_ns":1217416,"world_size":1},{"bucket_cap_mb":1,"communication_share":1.'
    '3628603534042596,"compute_inflation":1.6176762599685066,"compute_share":1.'
    '283489784921506,"efficiency":0.3778789456155103,"ideal_tn_ns":1217416.0,"m'
    'ode":"weak","t1_ns":1217416,"throughput_ratio":0.7557578912310206,"tn_ns":'
    '3221709,"world_size":2},{"bucket_cap_mb":25,"communication_share":0.054018'
    '91842764628,"compute_inflation":1.0,"compute_share":0.9459810815723537,"ef'
    'ficiency":1.0,"ideal_tn_ns":1122292.0,"mode":"weak","t1_ns":1122292,"throu'
    'ghput_ratio":1.0,"tn_ns":1122292,"world_size":1},{"bucket_cap_mb":25,"comm'
    'unication_share":1.7648784808231726,"compute_inflation":1.3961920263133356'
    ',"compute_share":1.3207712431345853,"efficiency":0.3240808547502166,"ideal'
    '_tn_ns":1122292.0,"mode":"weak","t1_ns":1122292,"throughput_ratio":0.64816'
    '17095004332,"tn_ns":3463000,"world_size":2}],"launches":[{"correctness":{"'
    'bucket_cap_mb":1,"ddp_sha256":"b1468c1196b05ed800c06071ccad6c38bd848ea1336'
    '0cd73335b4536d9491092","global_batch":4,"initial_sha256":"0bdd0bd3b3ba6c13'
    'e4cc704ed614b0d3cc31569cf5ee592a9a1c73b244a78546","max_abs_error":1.192092'
    '8955078125e-07,"max_abs_parameter":4.151123523712158,"max_abs_update":0.12'
    '697356939315796,"reference_sha256":"9cd7549831e1bfb9ccd184b180ad43b79449e8'
    '6b53e05afe1334b7eaede7ec86","rows_per_rank":4,"steps":2,"world_size":1},"l'
    'oad_average_after":[6.73291015625,11.04931640625,14.51904296875],"load_ave'
    'rage_before":[6.73291015625,11.04931640625,14.51904296875],"ranks":[{"allr'
    'educe_full_ns":[19625,16166,24083],"configurations":[{"allreduce_buckets_n'
    's":[21625,24958,25333],"backward_ns":[685708,1538000,663292],"bucket_bytes'
    '":[1056768,665600],"bucket_cap_mb":1,"forward_ns":[613334,575209,537500],"'
    'global_rows":4,"local_backward_ns":[535084,539125,491958],"local_forward_n'
    's":[728125,798166,567792],"mode":"strong","optimizer_ns":[100333,177750,87'
    '958],"rows_per_rank":4},{"allreduce_buckets_ns":[14083,25167,17708],"backw'
    'ard_ns":[641667,642583,651583],"bucket_bytes":[1722368],"bucket_cap_mb":25'
    ',"forward_ns":[564750,519042,525458],"global_rows":4,"local_backward_ns":['
    '484750,566542,530583],"local_forward_ns":[557000,887583,623709],"mode":"st'
    'rong","optimizer_ns":[82208,688459,102167],"rows_per_rank":4},{"allreduce_'
    'buckets_ns":[22500,21959,22541],"backward_ns":[590583,554958,1491417],"buc'
    'ket_bytes":[1056768,665600],"bucket_cap_mb":1,"forward_ns":[541333,403334,'
    '405458],"global_rows":2,"local_backward_ns":[401500,408292,428792],"local_'
    'forward_ns":[475666,477125,622833],"mode":"weak","optimizer_ns":[85500,805'
    '00,170916],"rows_per_rank":2},{"allreduce_buckets_ns":[42750,33708,17667],'
    '"backward_ns":[674666,587500,569458],"bucket_bytes":[1722368],"bucket_cap_'
    'mb":25,"forward_ns":[765459,441625,419167],"global_rows":2,"local_backward'
    '_ns":[429417,433000,1151708],"local_forward_ns":[527458,507417,523625],"mo'
    'de":"weak","optimizer_ns":[104792,93167,94750],"rows_per_rank":2}],"correc'
    'tness":{"bucket_cap_mb":1,"ddp_sha256":"b1468c1196b05ed800c06071ccad6c38bd'
    '848ea13360cd73335b4536d9491092","global_batch":4,"initial_sha256":"0bdd0bd'
    '3b3ba6c13e4cc704ed614b0d3cc31569cf5ee592a9a1c73b244a78546","max_abs_error"'
    ':1.1920928955078125e-07,"max_abs_parameter":4.151123523712158,"max_abs_upd'
    'ate":0.12697356939315796,"reference_sha256":"9cd7549831e1bfb9ccd184b180ad4'
    '3b79449e86b53e05afe1334b7eaede7ec86","rows_per_rank":4,"steps":2,"world_si'
    'ze":1},"gradient_bytes":1722368,"rank":0,"round":0,"torch_threads":1,"torc'
    'h_version":"2.15.0","world_size":1}],"round":0,"world_size":1},{"correctne'
    'ss":{"bucket_cap_mb":1,"ddp_sha256":"bd71e8cf207d3d129431e798356db2b0c625e'
    '800de9583171f7e0e9c83b77a0e","global_batch":4,"initial_sha256":"0bdd0bd3b3'
    'ba6c13e4cc704ed614b0d3cc31569cf5ee592a9a1c73b244a78546","max_abs_error":1.'
    '1920928955078125e-07,"max_abs_parameter":4.151123523712158,"max_abs_update'
    '":0.12697356939315796,"reference_sha256":"9cd7549831e1bfb9ccd184b180ad43b7'
    '9449e86b53e05afe1334b7eaede7ec86","rows_per_rank":2,"steps":2,"world_size"'
    ':2},"load_average_after":[6.673828125,10.96533203125,14.46875],"load_avera'
    'ge_before":[6.73291015625,11.04931640625,14.51904296875],"ranks":[{"allred'
    'uce_full_ns":[1827416,1733125,1367500],"configurations":[{"allreduce_bucke'
    'ts_ns":[2130292,1377708,2062583],"backward_ns":[1899958,2395167,2256042],"'
    'bucket_bytes":[1056768,665600],"bucket_cap_mb":1,"forward_ns":[953417,5299'
    '58,498541],"global_rows":4,"local_backward_ns":[486958,497375,752208],"loc'
    'al_forward_ns":[768375,834458,1521334],"mode":"strong","optimizer_ns":[129'
    '375,227875,136083],"rows_per_rank":2},{"allreduce_buckets_ns":[1339709,194'
    '4166,1755417],"backward_ns":[2289916,2569833,2083667],"bucket_bytes":[1722'
    '368],"bucket_cap_mb":25,"forward_ns":[1777209,505375,539041],"global_rows"'
    ':4,"local_backward_ns":[528583,525666,485166],"local_forward_ns":[783917,8'
    '99709,773125],"mode":"strong","optimizer_ns":[143459,228792,131333],"rows_'
    'per_rank":2},{"allreduce_buckets_ns":[1609042,1529417,2126167],"backward_n'
    's":[3376542,1904167,2567375],"bucket_bytes":[1056768,665600],"bucket_cap_m'
    'b":1,"forward_ns":[895292,523625,476375],"global_rows":4,"local_backward_n'
    's":[506292,479041,531500],"local_forward_ns":[844458,771125,924416],"mode"'
    ':"weak","optimizer_ns":[211500,137833,177959],"rows_per_rank":2},{"allredu'
    'ce_buckets_ns":[1378042,1673000,3106291],"backward_ns":[2424875,2828333,24'
    '01083],"bucket_bytes":[1722368],"bucket_cap_mb":25,"forward_ns":[905875,15'
    '61750,511583],"global_rows":4,"local_backward_ns":[504041,517833,532833],"'
    'local_forward_ns":[731250,806875,1033542],"mode":"weak","optimizer_ns":[13'
    '2250,149042,134959],"rows_per_rank":2}],"correctness":{"bucket_cap_mb":1,"'
    'ddp_sha256":"bd71e8cf207d3d129431e798356db2b0c625e800de9583171f7e0e9c83b77'
    'a0e","global_batch":4,"initial_sha256":"0bdd0bd3b3ba6c13e4cc704ed614b0d3cc'
    '31569cf5ee592a9a1c73b244a78546","max_abs_error":1.1920928955078125e-07,"ma'
    'x_abs_parameter":4.151123523712158,"max_abs_update":0.12697356939315796,"r'
    'eference_sha256":"9cd7549831e1bfb9ccd184b180ad43b79449e86b53e05afe1334b7ea'
    'ede7ec86","rows_per_rank":2,"steps":2,"world_size":2},"gradient_bytes":172'
    '2368,"rank":0,"round":0,"torch_threads":1,"torch_version":"2.15.0","world_'
    'size":2},{"allreduce_full_ns":[1835042,1802417,1234375],"configurations":['
    '{"allreduce_buckets_ns":[2264708,1523500,2058250],"backward_ns":[1889250,2'
    '439792,2138083],"bucket_bytes":[1056768,665600],"bucket_cap_mb":1,"forward'
    '_ns":[954875,581583,521750],"global_rows":4,"local_backward_ns":[486209,48'
    '7292,787209],"local_forward_ns":[763875,842792,1445916],"mode":"strong","o'
    'ptimizer_ns":[145583,180291,132917],"rows_per_rank":2},{"allreduce_buckets'
    '_ns":[1207667,1820959,1634583],"backward_ns":[2197292,2602541,2123250],"bu'
    'cket_bytes":[1722368],"bucket_cap_mb":25,"forward_ns":[1828542,499500,5432'
    '92],"global_rows":4,"local_backward_ns":[519250,524917,511917],"local_forw'
    'ard_ns":[824875,895167,817333],"mode":"strong","optimizer_ns":[144958,2054'
    '59,127625],"rows_per_rank":2},{"allreduce_buckets_ns":[1768958,1996084,204'
    '8125],"backward_ns":[3376459,1910458,2471958],"bucket_bytes":[1056768,6656'
    '00],"bucket_cap_mb":1,"forward_ns":[851583,509917,580458],"global_rows":4,'
    '"local_backward_ns":[506375,479000,525625],"local_forward_ns":[844458,7676'
    '25,923416],"mode":"weak","optimizer_ns":[211708,147833,166750],"rows_per_r'
    'ank":2},{"allreduce_buckets_ns":[1395167,1841375,3010375],"backward_ns":[2'
    '352167,2629417,2322417],"bucket_bytes":[1722368],"bucket_cap_mb":25,"forwa'
    'rd_ns":[906750,1647458,512000],"global_rows":4,"local_backward_ns":[503958'
    ',510791,520417],"local_forward_ns":[763375,822417,1034583],"mode":"weak","'
    'optimizer_ns":[147916,149083,134041],"rows_per_rank":2}],"correctness":{"b'
    'ucket_cap_mb":1,"ddp_sha256":"bd71e8cf207d3d129431e798356db2b0c625e800de95'
    '83171f7e0e9c83b77a0e","global_batch":4,"initial_sha256":"0bdd0bd3b3ba6c13e'
    '4cc704ed614b0d3cc31569cf5ee592a9a1c73b244a78546","max_abs_error":1.1920928'
    '955078125e-07,"max_abs_parameter":4.151123523712158,"max_abs_update":0.126'
    '97356939315796,"reference_sha256":"9cd7549831e1bfb9ccd184b180ad43b79449e86'
    'b53e05afe1334b7eaede7ec86","rows_per_rank":2,"steps":2,"world_size":2},"gr'
    'adient_bytes":1722368,"rank":1,"round":0,"torch_threads":1,"torch_version"'
    ':"2.15.0","world_size":2}],"round":0,"world_size":2}],"points":[{"allreduc'
    'e_buckets":{"count":3,"iqr_ns":3708,"max_ns":25333,"median_ns":24958,"min_'
    'ns":21625,"p25_ns":21625,"p75_ns":25333},"backward":{"count":3,"iqr_ns":87'
    '4708,"max_ns":1538000,"median_ns":685708,"min_ns":663292,"p25_ns":663292,"'
    'p75_ns":1538000},"backward_communication_ns":150624,"bucket_bytes":[105676'
    '8,665600],"bucket_cap_mb":1,"bucket_count":2,"compute":{"count":3,"iqr_ns"'
    ':367333,"max_ns":1515041,"median_ns":1363542,"min_ns":1147708,"p25_ns":114'
    '7708,"p75_ns":1515041},"compute_spread_median_ns":0,"exposed_communication'
    '_ns":35833,"forward":{"count":3,"iqr_ns":75834,"max_ns":613334,"median_ns"'
    ':575209,"min_ns":537500,"p25_ns":537500,"p75_ns":613334},"global_rows":4,"'
    'hidden_communication_ns":-10875,"local_backward":{"count":3,"iqr_ns":47167'
    ',"max_ns":539125,"median_ns":535084,"min_ns":491958,"p25_ns":491958,"p75_n'
    's":539125},"local_forward":{"count":3,"iqr_ns":230374,"max_ns":798166,"med'
    'ian_ns":728125,"min_ns":567792,"p25_ns":567792,"p75_ns":798166},"mode":"st'
    'rong","optimizer":{"count":3,"iqr_ns":89792,"max_ns":177750,"median_ns":10'
    '0333,"min_ns":87958,"p25_ns":87958,"p75_ns":177750},"rows_per_rank":4,"row'
    's_per_second":2858.4189370254576,"step":{"count":3,"iqr_ns":1002209,"max_n'
    's":2290959,"median_ns":1399375,"min_ns":1288750,"p25_ns":1288750,"p75_ns":'
    '2290959},"world_size":1},{"allreduce_buckets":{"count":3,"iqr_ns":11084,"m'
    'ax_ns":25167,"median_ns":17708,"min_ns":14083,"p25_ns":14083,"p75_ns":2516'
    '7},"backward":{"count":3,"iqr_ns":9916,"max_ns":651583,"median_ns":642583,'
    '"min_ns":641667,"p25_ns":641667,"p75_ns":651583},"backward_communication_n'
    's":112000,"bucket_bytes":[1722368],"bucket_cap_mb":25,"bucket_count":1,"co'
    'mpute":{"count":3,"iqr_ns":1018626,"max_ns":2142584,"median_ns":1256459,"m'
    'in_ns":1123958,"p25_ns":1123958,"p75_ns":2142584},"compute_spread_median_n'
    's":0,"exposed_communication_ns":32166,"forward":{"count":3,"iqr_ns":45708,'
    '"max_ns":564750,"median_ns":525458,"min_ns":519042,"p25_ns":519042,"p75_ns'
    '":564750},"global_rows":4,"hidden_communication_ns":-14458,"local_backward'
    '":{"count":3,"iqr_ns":81792,"max_ns":566542,"median_ns":530583,"min_ns":48'
    '4750,"p25_ns":484750,"p75_ns":566542},"local_forward":{"count":3,"iqr_ns":'
    '330583,"max_ns":887583,"median_ns":623709,"min_ns":557000,"p25_ns":557000,'
    '"p75_ns":887583},"mode":"strong","optimizer":{"count":3,"iqr_ns":606251,"m'
    'ax_ns":688459,"median_ns":102167,"min_ns":82208,"p25_ns":82208,"p75_ns":68'
    '8459},"rows_per_rank":4,"rows_per_second":3104.0838102628773,"step":{"coun'
    't":3,"iqr_ns":570876,"max_ns":1850084,"median_ns":1288625,"min_ns":1279208'
    ',"p25_ns":1279208,"p75_ns":1850084},"world_size":1},{"allreduce_buckets":{'
    '"count":3,"iqr_ns":582,"max_ns":22541,"median_ns":22500,"min_ns":21959,"p2'
    '5_ns":21959,"p75_ns":22541},"backward":{"count":3,"iqr_ns":936459,"max_ns"'
    ':1491417,"median_ns":590583,"min_ns":554958,"p25_ns":554958,"p75_ns":14914'
    '17},"backward_communication_ns":182291,"bucket_bytes":[1056768,665600],"bu'
    'cket_cap_mb":1,"bucket_count":2,"compute":{"count":3,"iqr_ns":259875,"max_'
    'ns":1222541,"median_ns":965917,"min_ns":962666,"p25_ns":962666,"p75_ns":12'
    '22541},"compute_spread_median_ns":0,"exposed_communication_ns":251499,"for'
    'ward":{"count":3,"iqr_ns":137999,"max_ns":541333,"median_ns":405458,"min_n'
    's":403334,"p25_ns":403334,"p75_ns":541333},"global_rows":2,"hidden_communi'
    'cation_ns":-228999,"local_backward":{"count":3,"iqr_ns":27292,"max_ns":428'
    '792,"median_ns":408292,"min_ns":401500,"p25_ns":401500,"p75_ns":428792},"l'
    'ocal_forward":{"count":3,"iqr_ns":147167,"max_ns":622833,"median_ns":47712'
    '5,"min_ns":475666,"p25_ns":475666,"p75_ns":622833},"mode":"weak","optimize'
    'r":{"count":3,"iqr_ns":90416,"max_ns":170916,"median_ns":85500,"min_ns":80'
    '500,"p25_ns":80500,"p75_ns":170916},"rows_per_rank":2,"rows_per_second":16'
    '42.8238170025693,"step":{"count":3,"iqr_ns":1028999,"max_ns":2067791,"medi'
    'an_ns":1217416,"min_ns":1038792,"p25_ns":1038792,"p75_ns":2067791},"world_'
    'size":1},{"allreduce_buckets":{"count":3,"iqr_ns":25083,"max_ns":42750,"me'
    'dian_ns":33708,"min_ns":17667,"p25_ns":17667,"p75_ns":42750},"backward":{"'
    'count":3,"iqr_ns":105208,"max_ns":674666,"median_ns":587500,"min_ns":56945'
    '8,"p25_ns":569458,"p75_ns":674666},"backward_communication_ns":154500,"buc'
    'ket_bytes":[1722368],"bucket_cap_mb":25,"bucket_count":1,"compute":{"count'
    '":3,"iqr_ns":736499,"max_ns":1770083,"median_ns":1061667,"min_ns":1033584,'
    '"p25_ns":1033584,"p75_ns":1770083},"compute_spread_median_ns":0,"exposed_c'
    'ommunication_ns":60625,"forward":{"count":3,"iqr_ns":346292,"max_ns":76545'
    '9,"median_ns":441625,"min_ns":419167,"p25_ns":419167,"p75_ns":765459},"glo'
    'bal_rows":2,"hidden_communication_ns":-26917,"local_backward":{"count":3,"'
    'iqr_ns":722291,"max_ns":1151708,"median_ns":433000,"min_ns":429417,"p25_ns'
    '":429417,"p75_ns":1151708},"local_forward":{"count":3,"iqr_ns":20041,"max_'
    'ns":527458,"median_ns":523625,"min_ns":507417,"p25_ns":507417,"p75_ns":527'
    '458},"mode":"weak","optimizer":{"count":3,"iqr_ns":11625,"max_ns":104792,"'
    'median_ns":94750,"min_ns":93167,"p25_ns":93167,"p75_ns":104792},"rows_per_'
    'rank":2,"rows_per_second":1782.0674120460628,"step":{"count":3,"iqr_ns":46'
    '1542,"max_ns":1544917,"median_ns":1122292,"min_ns":1083375,"p25_ns":108337'
    '5,"p75_ns":1544917},"world_size":1},{"allreduce_buckets":{"count":3,"iqr_n'
    's":741208,"max_ns":2264708,"median_ns":2062583,"min_ns":1523500,"p25_ns":1'
    '523500,"p75_ns":2264708},"backward":{"count":3,"iqr_ns":539834,"max_ns":24'
    '39792,"median_ns":2256042,"min_ns":1899958,"p25_ns":1899958,"p75_ns":24397'
    '92},"backward_communication_ns":1758667,"bucket_bytes":[1056768,665600],"b'
    'ucket_cap_mb":1,"bucket_count":2,"compute":{"count":3,"iqr_ns":1013958,"ma'
    'x_ns":2409625,"median_ns":1559708,"min_ns":1395667,"p25_ns":1395667,"p75_n'
    's":2409625},"compute_spread_median_ns":43583,"exposed_communication_ns":14'
    '30000,"forward":{"count":3,"iqr_ns":433125,"max_ns":954875,"median_ns":581'
    '583,"min_ns":521750,"p25_ns":521750,"p75_ns":954875},"global_rows":4,"hidd'
    'en_communication_ns":632583,"local_backward":{"count":3,"iqr_ns":300251,"m'
    'ax_ns":787209,"median_ns":497375,"min_ns":486958,"p25_ns":486958,"p75_ns":'
    '787209},"local_forward":{"count":3,"iqr_ns":752959,"max_ns":1521334,"media'
    'n_ns":842792,"min_ns":768375,"p25_ns":768375,"p75_ns":1521334},"mode":"str'
    'ong","optimizer":{"count":3,"iqr_ns":91792,"max_ns":227875,"median_ns":145'
    '583,"min_ns":136083,"p25_ns":136083,"p75_ns":227875},"rows_per_rank":2,"ro'
    'ws_per_second":1337.9233022087776,"step":{"count":3,"iqr_ns":311000,"max_n'
    's":3201666,"median_ns":2989708,"min_ns":2890666,"p25_ns":2890666,"p75_ns":'
    '3201666},"world_size":2},{"allreduce_buckets":{"count":3,"iqr_ns":604457,"'
    'max_ns":1944166,"median_ns":1755417,"min_ns":1339709,"p25_ns":1339709,"p75'
    '_ns":1944166},"backward":{"count":3,"iqr_ns":479291,"max_ns":2602541,"medi'
    'an_ns":2289916,"min_ns":2123250,"p25_ns":2123250,"p75_ns":2602541},"backwa'
    'rd_communication_ns":1764250,"bucket_bytes":[1722368],"bucket_cap_mb":25,"'
    'bucket_count":1,"compute":{"count":3,"iqr_ns":197292,"max_ns":1654167,"med'
    'ian_ns":1489083,"min_ns":1456875,"p25_ns":1456875,"p75_ns":1654167},"compu'
    'te_spread_median_ns":33124,"exposed_communication_ns":1818417,"forward":{"'
    'count":3,"iqr_ns":1323167,"max_ns":1828542,"median_ns":543292,"min_ns":505'
    '375,"p25_ns":505375,"p75_ns":1828542},"global_rows":4,"hidden_communicatio'
    'n_ns":-63000,"local_backward":{"count":3,"iqr_ns":16666,"max_ns":528583,"m'
    'edian_ns":525666,"min_ns":511917,"p25_ns":511917,"p75_ns":528583},"local_f'
    'orward":{"count":3,"iqr_ns":82376,"max_ns":899709,"median_ns":824875,"min_'
    'ns":817333,"p25_ns":817333,"p75_ns":899709},"mode":"strong","optimizer":{"'
    'count":3,"iqr_ns":97459,"max_ns":228792,"median_ns":144958,"min_ns":131333'
    ',"p25_ns":131333,"p75_ns":228792},"rows_per_rank":2,"rows_per_second":1209'
    '.3726379440666,"step":{"count":3,"iqr_ns":1416417,"max_ns":4210584,"median'
    '_ns":3307500,"min_ns":2794167,"p25_ns":2794167,"p75_ns":4210584},"world_si'
    'ze":2},{"allreduce_buckets":{"count":3,"iqr_ns":357209,"max_ns":2126167,"m'
    'edian_ns":1996084,"min_ns":1768958,"p25_ns":1768958,"p75_ns":2126167},"bac'
    'kward":{"count":3,"iqr_ns":1466084,"max_ns":3376542,"median_ns":2567375,"m'
    'in_ns":1910458,"p25_ns":1910458,"p75_ns":3376542},"backward_communication_'
    'ns":2061000,"bucket_bytes":[1056768,665600],"bucket_cap_mb":1,"bucket_coun'
    't":2,"compute":{"count":3,"iqr_ns":239417,"max_ns":1633875,"median_ns":156'
    '2541,"min_ns":1394458,"p25_ns":1394458,"p75_ns":1633875},"compute_spread_m'
    'edian_ns":6459,"exposed_communication_ns":1659168,"forward":{"count":3,"iq'
    'r_ns":371667,"max_ns":895292,"median_ns":580458,"min_ns":523625,"p25_ns":5'
    '23625,"p75_ns":895292},"global_rows":4,"hidden_communication_ns":336916,"l'
    'ocal_backward":{"count":3,"iqr_ns":52459,"max_ns":531500,"median_ns":50637'
    '5,"min_ns":479041,"p25_ns":479041,"p75_ns":531500},"local_forward":{"count'
    '":3,"iqr_ns":153291,"max_ns":924416,"median_ns":844458,"min_ns":771125,"p2'
    '5_ns":771125,"p75_ns":924416},"mode":"weak","optimizer":{"count":3,"iqr_ns'
    '":63875,"max_ns":211708,"median_ns":177959,"min_ns":147833,"p25_ns":147833'
    ',"p75_ns":211708},"rows_per_rank":2,"rows_per_second":1241.577063601958,"s'
    'tep":{"count":3,"iqr_ns":1915126,"max_ns":4483334,"median_ns":3221709,"min'
    '_ns":2568208,"p25_ns":2568208,"p75_ns":4483334},"world_size":2},{"allreduc'
    'e_buckets":{"count":3,"iqr_ns":1711124,"max_ns":3106291,"median_ns":184137'
    '5,"min_ns":1395167,"p25_ns":1395167,"p75_ns":3106291},"backward":{"count":'
    '3,"iqr_ns":427250,"max_ns":2828333,"median_ns":2424875,"min_ns":2401083,"p'
    '25_ns":2401083,"p75_ns":2828333},"backward_communication_ns":1907042,"buck'
    'et_bytes":[1722368],"bucket_cap_mb":25,"bucket_count":1,"compute":{"count"'
    ':3,"iqr_ns":286085,"max_ns":1701334,"median_ns":1482291,"min_ns":1415249,"'
    'p25_ns":1415249,"p75_ns":1701334},"compute_spread_median_ns":12293,"expose'
    'd_communication_ns":1980709,"forward":{"count":3,"iqr_ns":1135458,"max_ns"'
    ':1647458,"median_ns":906750,"min_ns":512000,"p25_ns":512000,"p75_ns":16474'
    '58},"global_rows":4,"hidden_communication_ns":-139334,"local_backward":{"c'
    'ount":3,"iqr_ns":28792,"max_ns":532833,"median_ns":517833,"min_ns":504041,'
    '"p25_ns":504041,"p75_ns":532833},"local_forward":{"count":3,"iqr_ns":27120'
    '8,"max_ns":1034583,"median_ns":822417,"min_ns":763375,"p25_ns":763375,"p75'
    '_ns":1034583},"mode":"weak","optimizer":{"count":3,"iqr_ns":14124,"max_ns"'
    ':149083,"median_ns":147916,"min_ns":134959,"p25_ns":134959,"p75_ns":149083'
    '},"rows_per_rank":2,"rows_per_second":1155.0678602367889,"step":{"count":3'
    ',"iqr_ns":1491500,"max_ns":4539125,"median_ns":3463000,"min_ns":3047625,"p'
    '25_ns":3047625,"p75_ns":4539125},"world_size":2}],"summary":{"efficiency_a'
    't_largest":{"strong":{"1":0.234032052628551,"25":0.1948034769463341},"weak'
    '":{"1":0.3778789456155103,"25":0.3240808547502166}},"largest_world_size":2'
    ',"launches":2,"one_minute_load_max":6.73291015625,"one_minute_load_min":6.'
    '673828125}},"schema_version":1,"simulator":{"default_bucket_cap_mb":25,"de'
    'fault_first_bucket_bytes":1048576,"modeled_torch":"2.15.0","sources":["tor'
    'ch/nn/parallel/distributed.py: _BucketCapacityConfig.create","torch/nn/par'
    'allel/distributed.py: _BucketCapacityConfig.compute_bucket_size_limits","t'
    "orch/nn/parallel/distributed.py: DistributedDataParallel._build_params_for"
    '_reducer","torch/nn/parallel/distributed.py: DistributedDataParallel._ddp_'
    'init_helper","torch/nn/parallel/distributed.py: DistributedDataParallel._p'
    're_forward","torch/include/torch/csrc/distributed/c10d/reducer.hpp: Reduce'
    'r::rebuild_buckets","torch/include/torch/csrc/distributed/c10d/reducer.hpp'
    ': Reducer::should_rebuild_buckets","torch/include/torch/csrc/distributed/c'
    '10d/reducer.hpp: compute_bucket_assignment_by_size","torch/include/torch/c'
    'src/distributed/c10d/reducer.hpp: kDefaultFirstBucketBytes"],"unmodeled":['
    '"static_graph=True","bucket_cap_mb_list","sparse gradients","DDP_SET_LAST_'
    'BUCKET_CAP=1","three or more dtype or device keys with two or more open bu'
    'ckets at the end of a rebuild"]},"step_rule":"each step is the largest dur'
    "ation over ranks; a point pools the timed steps of every round; step = for"
    "ward + backward + update of a DDP step; compute = local forward + local ba"
    "ckward under no_sync + the same update; exposed communication = median ste"
    'p - median compute","summary":{"check_cases":12,"check_exact_cases":12,"co'
    'nfig_sha256":"4b1d32312d838024ac1a6cdc0bf7700c79eaa58ad3241c171e7061e47db5'
    '55e8","correctness_bound":1e-05,"correctness_max_abs_error":1.192092895507'
    '8125e-07,"correctness_world_sizes":[1,2],"efficiency_at_largest":{"strong"'
    ':{"1":0.234032052628551,"25":0.1948034769463341},"weak":{"1":0.37787894561'
    '55103,"25":0.3240808547502166}},"label":"cpu_gloo_measurement","largest_wo'
    'rld_size":2,"load_average_after":[6.673828125,10.96533203125,14.46875],"lo'
    'ad_average_before":[6.36181640625,11.05029296875,14.5400390625],"measured"'
    ':true,"ready_order_not_reverse_registration":["gpt2"],"textbook_final_mism'
    'atches":2,"torch_version":"2.15.0"},"timer":"time.perf_counter_ns"}'
)


def recorded():
    return json.loads(RECORDED_REPORT_JSON)


def test_the_recorded_report_verifies_against_its_config():
    config = config_from_mapping(RECORDED_CONFIG)
    report = recorded()
    assert canonical_json_bytes(report).decode("ascii") == RECORDED_REPORT_JSON
    summary = verify_report(report, config=config)
    assert summary["report_sha256"] == RECORDED_SHA256
    assert summary["measured"] is True and summary["label"] == MEASUREMENT_LABEL
    assert summary["check_exact_cases"] == summary["check_cases"] == 12
    assert summary["ready_order_not_reverse_registration"] == ["gpt2"]
    assert summary["correctness_world_sizes"] == [1, 2]
    assert summary["correctness_max_abs_error"] <= config.correctness.max_abs_error


def test_the_recorded_readings_keep_the_stated_limits():
    report = recorded()
    assert report["boundary"]["gpu_used"] is False
    assert report["boundary"]["nccl_used"] is False
    assert report["environment"]["torch_threads_per_rank"] == 1
    assert report["environment"]["backend"] == "gloo"
    for launch in report["scaling"]["launches"]:
        assert all(output["torch_threads"] == 1 for output in launch["ranks"])
    efficiency = {
        (row["mode"], row["bucket_cap_mb"], row["world_size"]): row["efficiency"]
        for row in report["scaling"]["efficiency"]
    }
    assert all(value == 1.0 for key, value in efficiency.items() if key[2] == 1)
    assert all(value < 1.0 for key, value in efficiency.items() if key[2] == 2)


def test_the_cli_verifies_a_copy_of_the_recorded_file(tmp_path, capsys):
    report_path = tmp_path / "recorded.json"
    report_path.write_text(RECORDED_REPORT_JSON + "\n")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(RECORDED_CONFIG))
    assert (
        main(["verify", "--report", str(report_path), "--config", str(config_path)])
        == 0
    )
    assert capsys.readouterr().out.startswith(
        f"verified_ddp_bucket_measurement={RECORDED_SHA256} check_exact=12/12"
    )


def _reseal(report):
    return seal_report(
        {key: value for key, value in report.items() if key != REPORT_DIGEST_FIELD}
    )


def _rederive(report):
    config = config_from_mapping(report["config"])
    report["scaling"].update(derive_scaling(config, report["scaling"]["launches"]))
    report["summary"] = report_summary(report)


def _move_sweep_bytes(report):
    for launch in report["scaling"]["launches"]:
        for output in launch["ranks"]:
            for point in output["configurations"]:
                if point["bucket_cap_mb"] == 1:
                    point["bucket_bytes"][0] += 4
                    point["bucket_bytes"][1] -= 4
    _rederive(report)


def _one_rank_update(report):
    launch = report["scaling"]["launches"][1]
    assert launch["world_size"] == 2
    launch["ranks"][1]["correctness"]["max_abs_update"] = 123.0


def _rows_off_the_plan(report):
    launch = report["scaling"]["launches"][1]
    derived = report["scaling"]["correctness"][1]
    assert derived == launch["correctness"]
    for record in (derived, launch["correctness"]):
        record["rows_per_rank"] = 99
    for output in launch["ranks"]:
        output["correctness"]["rows_per_rank"] = 99


@pytest.mark.parametrize(
    "edit", [_move_sweep_bytes, _one_rank_update, _rows_off_the_plan]
)
def test_a_consistent_edit_of_a_checked_reading_is_rejected(edit):
    """Readings that the report says it checks must fail when changed.

    Each edit rebuilds every derived field and reseals, so only those checks
    can reject it: the simulator predicts each timed layout from the gpt2
    ready order, the replicas share one update size, and rows follow the plan.
    """

    report = copy.deepcopy(recorded())
    edit(report)
    with pytest.raises(DdpBucketVerificationError):
        verify_report(_reseal(report))


def test_a_resealed_edit_of_the_recorded_report_is_rejected():
    edits = (
        lambda report: report["scaling"]["launches"][1]["ranks"][1]["configurations"][
            0
        ]["backward_ns"].__setitem__(0, 10**12),
        lambda report: report.update(measured=False),
        lambda report: report["check"]["cases"][5]["autograd_ready_order"].reverse(),
        lambda report: report["config"]["scaling"].update(timed_steps=4),
    )
    for edit in edits:
        report = copy.deepcopy(recorded())
        edit(report)
        with pytest.raises(DdpBucketVerificationError):
            verify_report(_reseal(report))


def _outputs(report):
    return [
        output for launch in report["scaling"]["launches"] for output in launch["ranks"]
    ]


def _records(report):
    """Every copy of a correctness record: each rank's, each launch's, derived."""

    launches = report["scaling"]["launches"]
    return [
        record
        for record in [output["correctness"] for output in _outputs(report)]
        + [launch["correctness"] for launch in launches]
        + report["scaling"]["correctness"]
        if record is not None
    ]


def _floats(values):
    return [float(value) for value in values]


# Each edit changes only the JSON type of fields, so Python's == still finds
# every edited value equal to the recorded one.
TYPE_EDITS = {
    "boundary": lambda report: report["boundary"].update(gpu_used=0),
    "comparison": lambda report: report["check"]["comparisons"][0].update(exact=1),
    "summary": lambda report: report["summary"].update(measured=1),
    "simulator": lambda report: report["simulator"].update(default_bucket_cap_mb=25.0),
    "check_world_size": lambda report: report["check"].update(world_size=2.0),
    "derived_points": lambda report: report["scaling"]["points"][0].update(
        bucket_count=float(report["scaling"]["points"][0]["bucket_count"])
    ),
    "parameter_bytes": lambda report: [
        parameter.update(nbytes=float(parameter["nbytes"]))
        for case in report["check"]["cases"]
        for parameter in case["parameters"]
    ],
    "bucket_index": lambda report: [
        bucket.update(index=float(bucket["index"]))
        for case in report["check"]["cases"]
        for bucket in case["construction"] + case["final"]
    ],
    "logged_cap": lambda report: [
        case["logged"].update(
            bucket_cap_bytes=float(case["logged"]["bucket_cap_bytes"])
        )
        for case in report["check"]["cases"]
    ],
    "logged_sizes": lambda report: [
        case["logged"].update(bucket_sizes=_floats(case["logged"]["bucket_sizes"]))
        for case in report["check"]["cases"]
    ],
    "logged_rebuilt_sizes": lambda report: [
        case["logged"].update(
            rebuilt_bucket_sizes=_floats(case["logged"]["rebuilt_bucket_sizes"])
        )
        for case in report["check"]["cases"]
        if case["logged"]["has_rebuilt_buckets"]
    ],
    "launch_round": lambda report: [
        launch.update(round=False) for launch in report["scaling"]["launches"]
    ],
    "rank_threads": lambda report: [
        output.update(torch_threads=True) for output in _outputs(report)
    ],
    "point_rows": lambda report: [
        point.update(rows_per_rank=float(point["rows_per_rank"]))
        for output in _outputs(report)
        for point in output["configurations"]
    ],
    "correctness_steps": lambda report: [
        record.update(steps=2.0) for record in _records(report)
    ],
}


@pytest.mark.parametrize("name", sorted(TYPE_EDITS))
def test_a_resealed_change_of_json_type_is_rejected(name):
    """The verifier compares recorded and rebuilt fields as canonical JSON.

    So it refuses a field that keeps its value under Python's == but not its
    JSON type, such as an integer written as a float or false written as 0.
    """

    report = copy.deepcopy(recorded())
    TYPE_EDITS[name](report)
    assert report == recorded()
    with pytest.raises(DdpBucketVerificationError):
        verify_report(_reseal(report))


def test_a_fingerprint_must_stay_a_sha256_digest():
    """Ranks that agree on a fingerprint that is no digest are still refused."""

    report = copy.deepcopy(recorded())
    for record in _records(report):
        record["initial_sha256"] = None
    with pytest.raises(DdpBucketVerificationError, match="SHA-256"):
        verify_report(_reseal(report))
