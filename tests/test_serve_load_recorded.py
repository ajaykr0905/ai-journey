"""One real Day 87 report from the development host, verified on any host.

``RECORDED_REPORT_JSON`` is the canonical file that ``serve_load_cli run``
wrote on 2026-12-04 at 02:47 IST under the shared timing lock, with torch
2.15.0 on macOS 27.2.1 (arm64), on the CPU and on the Apple GPU through
MPS. The ``uptime`` command printed load averages of 5.45, 4.43 and 4.19
before and after the run, from other jobs. The run is short: a seeded
2-layer decoder of 30,592 parameters, 8 requests, batch sizes 1, 2 and 4,
one warmup and three timed passes of each side. So it describes that
moment only. The report is here to be verified, by a host without torch
too: the verifier needs no model and no device.
"""

import copy
import json

import pytest

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.serve_load_cli import EXIT_OK, EXIT_REJECTED, main
from ai_journey.serve_load_config import parse_config
from ai_journey.serve_load_verify import ServeLoadVerificationError, verify_report
from test_serve_load_config import pinned_mapping

RECORDED_SHA256 = "3df3156ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a9e8cd689c667"


def recorded_config():
    """The pinned config with the changes of the recorded run, and no others."""

    data = pinned_mapping()
    data["name"] = "day-87-serve-load-recorded"
    data["model"].update(
        vocab_size=64,
        block_size=32,
        embedding_dim=32,
        head_count=4,
        layer_count=2,
        feed_forward_expansion=4,
    )
    data["requests"].update(
        count=8,
        min_prompt_tokens=4,
        max_prompt_tokens=16,
        min_output_tokens=2,
        max_output_tokens=12,
    )
    data["load"].update(
        batch_sizes=[1, 2, 4], repeats=3, warmup=1, max_runtime_seconds=120
    )
    return parse_config(data)


# The canonical report of that run, byte for byte, without its final newline.
RECORDED_REPORT_JSON = (
    '{"checks":{"checked_passes":24,"mismatched_passes":0,"timed_passes":18,"warm'
    'up_passes":6},"config":{"load":{"batch_sizes":[1,2,4],"cpu_threads":1,"devic'
    'es":["cpu","mps"],"max_runtime_seconds":120,"repeats":3,"warmup":1},"model":'
    '{"block_size":32,"embedding_dim":32,"feed_forward_expansion":4,"head_count":'
    '4,"layer_count":2,"seed":87,"vocab_size":64},"name":"day-87-serve-load-recor'
    'ded","price_basis":{"currency":{"source":"azure-retail-prices-api","states":'
    '"The currency that Microsoft uses to price all Azure services is USD. Prices'
    ' shown in USD currency are Microsoft retail prices.","status":"declared","va'
    'lue":"USD"},"price_field":{"source":"azure-retail-prices-api","states":"reta'
    "ilPrice: Microsoft Retail Prices without discount. type: Meter consumption t"
    'ype. Other types are Reservation and Consumption.","status":"declared","valu'
    'e":"retailPrice"}},"prices":[{"gpus":{"source":"azure-nc-a100-v4-sizes","sta'
    'tes":"Size Name | Accelerators (Qty.) | Accelerator-Memory (GB): Standard_NC'
    '24ads_A100_v4 | 1 | 80. Accelerators: Nvidia PCIe A100 GPU (80GB)","status":'
    '"declared","value":1},"instance":"Azure Standard_NC24ads_A100_v4 virtual mac'
    'hine, Linux, type Consumption (pay as you go)","key":"azure-nc24ads-a100-v4"'
    ',"region":"eastus","usd_per_hour":{"source":"azure-prices-nc24ads-a100-v4","'
    'states":"\\"armSkuName\\": \\"Standard_NC24ads_A100_v4\\", \\"productName\\": \\"NC'
    'ads A100 v4 Series Linux\\", \\"meterName\\": \\"NC24ads_A100_v4\\", \\"type\\": \\"'
    'Consumption\\", \\"retailPrice\\": 3.673, \\"unitOfMeasure\\": \\"1 Hour\\", \\"curr'
    'encyCode\\": \\"USD\\"","status":"declared","value":"3.673"},"vcpus":{"source":'
    '"azure-nc-a100-v4-sizes","states":"Size Name | vCPUs (Qty.) | Memory (GiB): '
    'Standard_NC24ads_A100_v4 | 24 | 220","status":"declared","value":24}},{"gpus'
    '":{"source":"azure-dpsv6-sizes","states":"Part | Quantity Count Units: Accel'
    'erators | None","status":"declared","value":0},"instance":"Azure Standard_D1'
    "6ps_v6 virtual machine, Azure Cobalt 100 Arm64 CPU, type Consumption (pay as"
    ' you go)","key":"azure-d16ps-v6","region":"eastus","usd_per_hour":{"source":'
    '"azure-prices-d16ps-v6","states":"\\"armSkuName\\": \\"Standard_D16ps_v6\\", \\"p'
    'roductName\\": \\"Virtual Machines Dpsv6 Series\\", \\"meterName\\": \\"D16ps v6\\"'
    ', \\"type\\": \\"Consumption\\", \\"retailPrice\\": 0.562, \\"unitOfMeasure\\": \\"1 '
    'Hour\\", \\"currencyCode\\": \\"USD\\"","status":"declared","value":"0.562"},"vcp'
    'us":{"source":"azure-dpsv6-sizes","states":"Size Name | vCPUs (Qty.) | Memor'
    'y (GiB): Standard_D16ps_v6 | 16 | 64. Processor: Azure Cobalt 100 [Arm64]","'
    'status":"declared","value":16}}],"requests":{"count":8,"max_output_tokens":1'
    '2,"max_prompt_tokens":16,"min_output_tokens":2,"min_prompt_tokens":4,"seed":'
    '87},"schema_version":1,"sources":{"azure-dpsv6-sizes":{"read_on":"2026-12-04'
    '","title":"Dpsv6 sizes series, Azure Virtual Machines, Microsoft Learn","url'
    '":"https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/general-pu'
    'rpose/dpsv6-series"},"azure-nc-a100-v4-sizes":{"read_on":"2026-12-04","title'
    '":"NC_A100_v4 sizes series, Azure Virtual Machines, Microsoft Learn","url":"'
    "https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerat"
    'ed/nca100v4-series"},"azure-prices-d16ps-v6":{"read_on":"2026-12-04","title"'
    ':"Azure Retail Prices API response for armSkuName Standard_D16ps_v6 in armRe'
    'gionName eastus","url":"https://prices.azure.com/api/retail/prices?$filter=a'
    "rmSkuName%20eq%20%27Standard_D16ps_v6%27%20and%20armRegionName%20eq%20%27eas"
    'tus%27"},"azure-prices-nc24ads-a100-v4":{"read_on":"2026-12-04","title":"Azu'
    "re Retail Prices API response for armSkuName Standard_NC24ads_A100_v4 in arm"
    'RegionName eastus","url":"https://prices.azure.com/api/retail/prices?$filter'
    "=armSkuName%20eq%20%27Standard_NC24ads_A100_v4%27%20and%20armRegionName%20eq"
    '%20%27eastus%27"},"azure-retail-prices-api":{"read_on":"2026-12-04","title":'
    '"Azure Retail Prices REST API overview, Microsoft Learn","url":"https://lear'
    "n.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-pr"
    'ices"}},"statement":"A closed-loop load test of the batched KV-cache decode '
    "loop of this repository. It serves a seeded, untrained decoder on the CPU, a"
    "nd on the Apple GPU through MPS when torch reports MPS. Every time is a meas"
    "urement of the host that runs it. No vLLM, CUDA, NVIDIA GPU or cloud instanc"
    "e runs. The hourly prices are declared inputs from the Azure Retail Prices A"
    "PI, read on 2026-12-04. A cost row divides a declared price by the tokens pe"
    "r hour of this host, so it shows the arithmetic, not the cost of that instan"
    'ce."},"config_sha256":"12e495102760719e646e91c80bf4406619b84a549352beff38514'
    '0d12ec38b64","costs":{"boundary":"Each usd_per_hour is a declared Azure reta'
    "il price, and each throughput is a measurement of the host that made this re"
    "port. This host is not that instance. A row shows the arithmetic of the cost"
    " formula with the throughput of this host, not the cost per token on the ins"
    'tance.","rows":[{"batch_size":1,"device":"cpu","output_tokens_per_hour":2754'
    '1620.461974446,"price":"azure-nc24ads-a100-v4","side":"cpu-batch-1","usd_per'
    '_hour":"3.673","usd_per_million_output_tokens":0.13336179710526316,"usd_per_'
    'million_output_tokens_range":[0.12803739697368421,0.16492625601364522]},{"ba'
    'tch_size":2,"device":"cpu","output_tokens_per_hour":49306181.293926835,"pric'
    'e":"azure-nc24ads-a100-v4","side":"cpu-batch-2","usd_per_hour":"3.673","usd_'
    'per_million_output_tokens":0.07449370248538012,"usd_per_million_output_token'
    's_range":[0.0717744474122807,0.08290503358187135]},{"batch_size":4,"device":'
    '"cpu","output_tokens_per_hour":85569810.70389926,"price":"azure-nc24ads-a100'
    '-v4","side":"cpu-batch-4","usd_per_hour":"3.673","usd_per_million_output_tok'
    'ens":0.042924016890838204,"usd_per_million_output_tokens_range":[0.041271274'
    '28849903,0.05013977932748538]},{"batch_size":1,"device":"mps","output_tokens'
    '_per_hour":2198734.362640323,"price":"azure-nc24ads-a100-v4","side":"mps-bat'
    'ch-1","usd_per_hour":"3.673","usd_per_million_output_tokens":1.6705064797319'
    '689,"usd_per_million_output_tokens_range":[1.5628045255409357,1.708106830375'
    '2436]},{"batch_size":2,"device":"mps","output_tokens_per_hour":3120412.28492'
    '93468,"price":"azure-nc24ads-a100-v4","side":"mps-batch-2","usd_per_hour":"3'
    '.673","usd_per_million_output_tokens":1.1770880462621833,"usd_per_million_ou'
    'tput_tokens_range":[1.1581263985575048,1.1797290084405458]},{"batch_size":4,'
    '"device":"mps","output_tokens_per_hour":5157901.020834577,"price":"azure-nc2'
    '4ads-a100-v4","side":"mps-batch-4","usd_per_hour":"3.673","usd_per_million_o'
    'utput_tokens":0.7121113773148148,"usd_per_million_output_tokens_range":[0.62'
    '92399055019493,0.9328612906578947]},{"batch_size":1,"device":"cpu","output_t'
    'okens_per_hour":27541620.461974446,"price":"azure-d16ps-v6","side":"cpu-batc'
    'h-1","usd_per_hour":"0.562","usd_per_million_output_tokens":0.02040548052631'
    '579,"usd_per_million_output_tokens_range":[0.01959080236842105,0.02523510914'
    '2300195]},{"batch_size":2,"device":"cpu","output_tokens_per_hour":49306181.2'
    '93926835,"price":"azure-d16ps-v6","side":"cpu-batch-2","usd_per_hour":"0.562'
    '","usd_per_million_output_tokens":0.011398165204678363,"usd_per_million_outp'
    'ut_tokens_range":[0.010982096228070176,0.01268516985380117]},{"batch_size":4'
    ',"device":"cpu","output_tokens_per_hour":85569810.70389926,"price":"azure-d1'
    '6ps-v6","side":"cpu-batch-4","usd_per_hour":"0.562","usd_per_million_output_'
    'tokens":0.00656773686159844,"usd_per_million_output_tokens_range":[0.0063148'
    '53294346979,0.007671809415204679]},{"batch_size":1,"device":"mps","output_to'
    'kens_per_hour":2198734.362640323,"price":"azure-d16ps-v6","side":"mps-batch-'
    '1","usd_per_hour":"0.562","usd_per_million_output_tokens":0.2556015904191033'
    ',"usd_per_million_output_tokens_range":[0.2391222824269006,0.261354761413255'
    '37]},{"batch_size":2,"device":"mps","output_tokens_per_hour":3120412.2849293'
    '468,"price":"azure-d16ps-v6","side":"mps-batch-2","usd_per_hour":"0.562","us'
    'd_per_million_output_tokens":0.18010440566276803,"usd_per_million_output_tok'
    'ens_range":[0.1772031135282651,0.180508495165692]},{"batch_size":4,"device":'
    '"mps","output_tokens_per_hour":5157901.020834577,"price":"azure-d16ps-v6","s'
    'ide":"mps-batch-4","usd_per_hour":"0.562","usd_per_million_output_tokens":0.'
    '10895905092592592,"usd_per_million_output_tokens_range":[0.09627901630604288'
    ',0.14273565078947367]}]},"devices":{"cpu_threads":1,"run":["cpu","mps"],"ski'
    'pped":{}},"environment":{"cpu_count":11,"numpy_version":"1.26.4","platform_m'
    'achine":"arm64","platform_system":"Darwin","python_implementation":"CPython"'
    ',"python_version":"3.11.14","torch_version":"2.15.0"},"evidence_boundary":{"'
    'cloud_instance_used":false,"cuda_used":false,"host_specific":true,"http_serv'
    'er_used":false,"instance_cost_claim":false,"local_engine_this_host":true,"nv'
    'idia_gpu_used":false,"portable_performance_claim":false,"production_claim":f'
    'alse,"statement":"These are wall-clock times of the batched decode loop of t'
    "his repository, in one Python process on the host that made this report, at "
    "the recorded load averages. The model is a seeded, untrained decoder, so its"
    " tokens are not text. No vLLM, HTTP server, tokenizer, CUDA, NVIDIA GPU or c"
    "loud instance ran. The prices are declared Azure retail prices, and each cos"
    "t row applies one of them to the throughput of this host: it is not the cost"
    ' of a token on that instance.","tokenizer_used":false,"trained_model":false,'
    '"vllm_used":false},"host_load":{"after":[5.447265625,4.42529296875,4.1899414'
    '0625],"before":[5.447265625,4.42529296875,4.18994140625],"source":"os.getloa'
    "davg(): the 1, 5 and 15 minute load averages that uptime prints, read before"
    ' and after the run and before and after each timed pass"},"kind":"serve_load'
    '_test","label":"host-specific in-process serving load-test measurement","mea'
    'sured":true,"measurement_scope":"local_engine_this_host","method":{"check":"'
    "after the clock stops, every warmup and timed pass must return each output e"
    "qual to the reference token for token; the model weights must keep their SHA"
    '-256 (transformer_lab.model_fingerprint) on every device","cost":"usd_per_mi'
    "llion_output_tokens = usd_per_hour * wall_ns * 10**6 / (output_tokens * 3600"
    " * 10**9) with the median wall_ns of the side, as exact fractions rounded on"
    'ce to a float; the range uses the p25 (faster) and the p75 (slower) wall_ns"'
    ',"draw":"value = low + (the first 8 bytes of SHA-256(f\'{seed}:{index}:{field'
    "}'), a big-endian integer) mod (high - low + 1); fields prompt_tokens, outpu"
    't_tokens and token-{position}","engine":"serve_load_engine.SlotEngine: B slo'
    "ts of slot_tokens keys and values in each layer; a decode step runs all B sl"
    "ots with one token each and masks every key after the slot position; a prefi"
    "ll runs the admitted prompts right-padded under the causal mask; the next to"
    'ken is the argmax","load":"os.getloadavg(): the 1, 5 and 15 minute load aver'
    "ages that uptime prints, read before and after the run and before and after "
    'each timed pass","margin":"the smallest lead of a reference token over the l'
    "argest other logit, from one full forward pass of the CPU model over each pr"
    "ompt and output; the run stops before its first pass when the lead is not ab"
    "ove zero; a run returns another token only after a numeric change larger tha"
    'n the lead","metrics":"with E[t] the end of tick t from the pass start and E'
    "[-1] = 0, a request admitted at tick a with its last token at tick c and n o"
    "utput tokens has ttft_ns = E[a] - E[a - 1], tpot_ns = (E[c] - E[a]) // (n - "
    "1) and e2e_ns = E[c] - E[a - 1]; each side pools every request of its timed "
    'passes","model":"kv bytes from inference_kv.KVCacheLayout(layers, kv_heads=h'
    "ead_count, head_dim, context_tokens=slot_tokens, batch_size=B, bytes_per_ele"
    "ment=4); resident tokens from serve_load_mix.resident_tokens; decode FLOPs a"
    "nd bytes from inference_work.estimate_decode_step_work and estimate_decode_m"
    "emory_traffic with context_tokens=slot_tokens and 4 bytes for each weight; w"
    'eight bytes per output token = weight bytes / B","rates":"output_tokens_per_'
    "second = output_tokens * 10**9 / median wall_ns of the timed passes, one div"
    "ision of exact integers; the range uses the p75 (slower) and the p25 (faster"
    ') wall_ns","reference":"transformer_cache.generate_cached(model, prompt, new'
    "_tokens=n, top_k=1, seed=0) on the CPU, one request at a time; every warmup "
    'and timed run must return each output equal to it token for token","rotation'
    '":"each side runs its warmup passes first, untimed, in side order; then repe'
    "at r visits the sides in side order shifted by r: side (r + k) mod S for k ="
    ' 0 .. S - 1","schedule":"closed loop at concurrency B: the first B requests '
    "start at tick 0; a request starts at the end of the tick in which an earlier"
    " request returns its last token, and the next tick admits it; a tick runs on"
    "e decode step for the running requests, then one prefill for the admitted on"
    "es, and returns one token for each of them; ticks follow inference_batching."
    "simulate_continuous_batching with every arrival at tick 0 and max_resident_t"
    'okens = B * slot_tokens","slots":"an admitted request takes the lowest free '
    "slot, in admission order; a slot is free again after the tick of the last to"
    'ken of its request","statistics":"nearest rank: sorted samples[ceil(p * n / '
    "100) - 1] for p in 25, 50, 75 and 90; median is p50 and IQR is p75 - p25; no"
    ' interpolation","tick":"a tick runs the decode step for its running requests'
    ", then the prefill for its admitted ones, then copies the new tokens to host"
    " memory with Tensor.tolist(), which waits for the device; the clock reads ti"
    'me.perf_counter_ns() at the start of each pass and after each tick"},"mix":{'
    '"mix_sha256":"e459c3ba8f64147b4289f56caa0f7f8896b99870fe9c3750ac479b2626b1f2'
    '5d","output_tokens":57,"prompt_tokens":79,"requests":8},"model":{"dtype":"fl'
    'oat32","model_sha256":"192e4a79633a953373d61ab97212b613272b542867512e7e3698f'
    '621afb0c833","parameter_count":30592},"models":{"boundary":"An analytical mo'
    "del of this engine and schedule from the Day 61 helpers. No clock, cache cou"
    'nter or device measured these numbers.","rows":[{"batch_size":1,"decode_flop'
    's_per_byte":0.5,"decode_step_bytes":136704,"decode_step_flops":68352,"kv_all'
    'ocated_bytes":14336,"kv_bytes_per_token":512,"kv_mean_resident_fraction":0.4'
    '417293233082707,"kv_peak_resident_tokens":21,"weight_bytes_per_output_token"'
    ':122368.0},{"batch_size":2,"decode_flops_per_byte":0.9050847457627119,"decod'
    'e_step_bytes":151040,"decode_step_flops":136704,"kv_allocated_bytes":28672,"'
    'kv_bytes_per_token":512,"kv_mean_resident_fraction":0.4341133004926108,"kv_p'
    'eak_resident_tokens":40,"weight_bytes_per_output_token":61184.0},{"batch_siz'
    'e":4,"decode_flops_per_byte":1.5213675213675213,"decode_step_bytes":179712,"'
    'decode_step_flops":273408,"kv_allocated_bytes":57344,"kv_bytes_per_token":51'
    '2,"kv_mean_resident_fraction":0.41964285714285715,"kv_peak_resident_tokens":'
    '67,"weight_bytes_per_output_token":30592.0}]},"percentile_method":"nearest r'
    "ank: sorted samples[ceil(p * n / 100) - 1] for p in 25, 50, 75 and 90; media"
    'n is p50 and IQR is p75 - p25; no interpolation","reference":{"min_lead":8.7'
    '29100227355957e-05,"outputs":[[51,7,62,59,0,44,26,9,7],[12,54],[36,20,40,32,'
    "20,52,35,44,32,23],[45,44,17,43,5,25,18,44,17],[26,37,59,23,42,37,20,53,21,3"
    '5,18],[12,21,38,5,1,25],[63,19,38,5,1],[23,38,27,26,9]],"outputs_sha256":"f4'
    '09d25d517e766fdd0cc4a0c890028574a33cce32614f23c56eae06a783a2ed"},"report_sha'
    '256":"3df3156ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a9e8cd689c667","run'
    '":{"elapsed_ns":1037621667,"max_runtime_ns":120000000000},"runner":"serve_lo'
    'ad_bench.run_bench","schema_version":1,"sides":[{"batch_size":1,"device":"cp'
    'u","e2e":{"count":24,"iqr_ns":616500,"max_ns":1746167,"median_ns":991250,"mi'
    'n_ns":317084,"p25_ns":641042,"p75_ns":1257542,"p90_ns":1579459},"kv_bytes":1'
    '4336,"output_tokens":57,"output_tokens_per_second":7650.450128326234,"output'
    '_tokens_per_second_range":[6186.266531711996,7968.592004314783],"passes":[{"'
    'load_after":[5.447265625,4.42529296875,4.18994140625],"load_before":[5.44726'
    '5625,4.42529296875,4.18994140625],"position":0,"repeat":0,"tick_ns":[206042,'
    "137333,126583,123667,121167,120958,120250,120167,119791,201084,116000,130041"
    ",123500,117875,118584,118875,117750,118083,118417,117583,116917,156708,11633"
    "3,119167,117958,118125,118125,117834,117041,117375,168125,114209,117791,1179"
    "59,116958,117458,118292,117583,117459,118375,117583,172875,112417,117833,117"
    "833,117125,118500,168834,111000,112875,117291,117417,150917,114250,116875,11"
    '8625,117291]},{"load_after":[5.447265625,4.42529296875,4.18994140625],"load_'
    'before":[5.447265625,4.42529296875,4.18994140625],"position":5,"repeat":1,"t'
    'ick_ns":[342875,195208,166417,162166,159209,157791,156000,160125,155500,2472'
    "09,158791,186292,156708,155000,159625,155459,153500,153583,153292,153458,152"
    "542,215875,156041,153584,152041,152917,152083,152375,152417,152875,219125,15"
    "6083,152500,152500,151542,152042,152333,151583,152209,153583,152667,230208,1"
    "54750,153125,151042,150833,151292,207625,129625,127666,126500,126042,167417,"
    '131750,127083,125750,126125]},{"load_after":[5.447265625,4.42529296875,4.189'
    '94140625],"load_before":[5.447265625,4.42529296875,4.18994140625],"position"'
    ':4,"repeat":2,"tick_ns":[232250,146167,129583,127209,125125,125250,123833,12'
    "4208,123917,196542,126291,146625,126417,123583,123250,123042,125583,122209,1"
    "22041,121375,122292,164917,125458,122750,121708,120959,121041,121375,120750,"
    "120750,169834,122625,120333,120792,120416,120792,120750,121375,121333,120417"
    ",120042,184750,122750,121166,121625,119792,120125,180625,122458,120209,12045"
    '8,120333,156250,122709,120166,120542,121375]}],"side":"cpu-batch-1","tick_ki'
    'nds":{"decode":{"count":147,"iqr_ns":32999,"max_ns":195208,"median_ns":12229'
    '2,"min_ns":111000,"p25_ns":118584,"p75_ns":151583,"p90_ns":155000,"ticks_per'
    '_pass":49},"prefill":{"count":24,"iqr_ns":42708,"max_ns":342875,"median_ns":'
    '180625,"min_ns":130041,"p25_ns":164917,"p75_ns":207625,"p90_ns":232250,"tick'
    's_per_pass":8}},"ticks":57,"timed_passes":3,"tokens_per_tick":1.0,"tpot":{"c'
    'ount":24,"iqr_ns":10417,"max_ns":164052,"median_ns":121848,"min_ns":114645,"'
    'p25_ns":117744,"p75_ns":128161,"p90_ns":154796},"ttft":{"count":24,"iqr_ns":'
    '42708,"max_ns":342875,"median_ns":180625,"min_ns":130041,"p25_ns":164917,"p7'
    '5_ns":207625,"p90_ns":232250},"wall":{"count":3,"iqr_ns":2060875,"max_ns":92'
    '13958,"median_ns":7450542,"min_ns":7153083,"p25_ns":7153083,"p75_ns":9213958'
    ',"p90_ns":9213958}},{"batch_size":2,"device":"cpu","e2e":{"count":24,"iqr_ns'
    '":592459,"max_ns":1693375,"median_ns":1085125,"min_ns":322667,"p25_ns":76283'
    '3,"p75_ns":1355292,"p90_ns":1468041},"kv_bytes":28672,"output_tokens":57,"ou'
    'tput_tokens_per_second":13696.161470535231,"output_tokens_per_second_range":'
    '[12306.584216870513,14215.055838983819],"passes":[{"load_after":[5.447265625'
    ',4.42529296875,4.18994140625],"load_before":[5.447265625,4.42529296875,4.189'
    '94140625],"position":1,"repeat":0,"tick_ns":[214500,108167,224625,106291,104'
    "584,103250,103083,103292,102666,247917,105292,102500,259541,105417,102958,10"
    "2542,103000,102167,266250,108583,103500,102792,104333,263833,244167,106458,1"
    '02417,102792,102916]},{"load_after":[5.447265625,4.42529296875,4.18994140625'
    '],"load_before":[5.447265625,4.42529296875,4.18994140625],"position":0,"repe'
    'at":1,"tick_ns":[287292,124375,241083,109334,106750,105458,104542,108541,104'
    "334,261166,106584,111250,268333,104667,103333,102750,102667,103333,270792,10"
    '4375,103333,102583,101875,265209,246208,104583,102459,102416,102125]},{"load'
    '_after":[5.447265625,4.42529296875,4.18994140625],"load_before":[5.447265625'
    ',4.42529296875,4.18994140625],"position":5,"repeat":2,"tick_ns":[222625,1298'
    "34,266541,126125,123375,123084,121125,121291,121292,276583,124084,123083,285"
    "333,123500,123209,129041,121959,121625,298791,124125,121834,121500,122458,29"
    '6417,274125,123375,121916,122250,121167]}],"side":"cpu-batch-2","tick_kinds"'
    ':{"decode":{"count":66,"iqr_ns":18834,"max_ns":129834,"median_ns":105417,"mi'
    'n_ns":101875,"p25_ns":103000,"p75_ns":121834,"p90_ns":123500,"ticks_per_pass'
    '":22},"mixed":{"count":18,"iqr_ns":26208,"max_ns":298791,"median_ns":265209,'
    '"min_ns":224625,"p25_ns":247917,"p75_ns":274125,"p90_ns":296417,"ticks_per_p'
    'ass":6},"prefill":{"count":3,"iqr_ns":72792,"max_ns":287292,"median_ns":2226'
    '25,"min_ns":214500,"p25_ns":214500,"p75_ns":287292,"p90_ns":287292,"ticks_pe'
    'r_pass":1}},"ticks":29,"timed_passes":3,"tokens_per_tick":1.9655172413793103'
    ',"tpot":{"count":24,"iqr_ns":18988,"max_ns":160416,"median_ns":125364,"min_n'
    's":102895,"p25_ns":119970,"p75_ns":138958,"p90_ns":143979},"ttft":{"count":2'
    '4,"iqr_ns":33042,"max_ns":298791,"median_ns":263833,"min_ns":214500,"p25_ns"'
    ':241083,"p75_ns":274125,"p90_ns":287292},"wall":{"count":3,"iqr_ns":621834,"'
    'max_ns":4631667,"median_ns":4161750,"min_ns":4009833,"p25_ns":4009833,"p75_n'
    's":4631667,"p90_ns":4631667}},{"batch_size":4,"device":"cpu","e2e":{"count":'
    '24,"iqr_ns":741500,"max_ns":2082542,"median_ns":1208166,"min_ns":369458,"p25'
    '_ns":851500,"p75_ns":1593000,"p90_ns":1809584},"kv_bytes":57344,"output_toke'
    'ns":57,"output_tokens_per_second":23769.39186219424,"output_tokens_per_secon'
    'd_range":[20348.669089943258,24721.256984839365],"passes":[{"load_after":[5.'
    '447265625,4.42529296875,4.18994140625],"load_before":[5.447265625,4.42529296'
    '875,4.18994140625],"position":2,"repeat":0,"tick_ns":[254833,115250,270833,1'
    "12584,109750,111208,110250,109542,109875,307916,252667,112708,109042,109750,"
    '109500]},{"load_after":[5.447265625,4.42529296875,4.18994140625],"load_befor'
    'e":[5.447265625,4.42529296875,4.18994140625],"position":1,"repeat":1,"tick_n'
    's":[255500,113958,276959,123750,127416,121292,120875,119375,120042,320833,25'
    '6667,112916,109459,110125,108875]},{"load_after":[5.447265625,4.42529296875,'
    '4.18994140625],"load_before":[5.447265625,4.42529296875,4.18994140625],"posi'
    'tion":0,"repeat":2,"tick_ns":[298208,146250,319250,140417,138083,138083,1370'
    '84,138208,137417,356666,299334,140291,137709,136541,137625]}],"side":"cpu-ba'
    'tch-4","tick_kinds":{"decode":{"count":33,"iqr_ns":27292,"max_ns":146250,"me'
    'dian_ns":119375,"min_ns":108875,"p25_ns":110125,"p75_ns":137417,"p90_ns":138'
    '208,"ticks_per_pass":11},"mixed":{"count":9,"iqr_ns":48417,"max_ns":356666,"'
    'median_ns":299334,"min_ns":252667,"p25_ns":270833,"p75_ns":319250,"p90_ns":3'
    '56666,"ticks_per_pass":3},"prefill":{"count":3,"iqr_ns":43375,"max_ns":29820'
    '8,"median_ns":255500,"min_ns":254833,"p25_ns":254833,"p75_ns":298208,"p90_ns'
    '":298208,"ticks_per_pass":1}},"ticks":15,"timed_passes":3,"tokens_per_tick":'
    '3.8,"tpot":{"count":24,"iqr_ns":29339,"max_ns":183495,"median_ns":144554,"mi'
    'n_ns":110250,"p25_ns":131161,"p75_ns":160500,"p90_ns":176329},"ttft":{"count'
    '":24,"iqr_ns":52416,"max_ns":356666,"median_ns":276959,"min_ns":252667,"p25_'
    'ns":255500,"p75_ns":307916,"p90_ns":320833},"wall":{"count":3,"iqr_ns":49545'
    '8,"max_ns":2801166,"median_ns":2398042,"min_ns":2305708,"p25_ns":2305708,"p7'
    '5_ns":2801166,"p90_ns":2801166}},{"batch_size":1,"device":"mps","e2e":{"coun'
    't":24,"iqr_ns":6056499,"max_ns":20184083,"median_ns":11671375,"min_ns":57970'
    '41,"p25_ns":7454334,"p75_ns":13510833,"p90_ns":16895916},"kv_bytes":14336,"o'
    'utput_tokens":57,"output_tokens_per_second":610.7595451778675,"output_tokens'
    '_per_second_range":[597.3149686156569,652.8505395929972],"passes":[{"load_af'
    'ter":[5.447265625,4.42529296875,4.18994140625],"load_before":[5.447265625,4.'
    '42529296875,4.18994140625],"position":3,"repeat":0,"tick_ns":[1682500,529116'
    "7,960833,1591458,911834,932041,912209,894750,937416,5690125,933959,5213458,9"
    "54292,920333,892875,889667,934666,945584,909916,904417,920208,4128625,100100"
    "0,868042,2032917,937625,913125,914833,911833,922125,1736292,1905292,924791,9"
    "19917,944792,923083,983917,1067041,1075584,1905666,919667,5814167,1110125,10"
    "76208,937750,969208,1763917,1649333,2977000,1099167,1088792,955541,1742792,1"
    '814292,1999000,1094291,1057959]},{"load_after":[5.447265625,4.42529296875,4.'
    '18994140625],"load_before":[5.447265625,4.42529296875,4.18994140625],"positi'
    'on":2,"repeat":1,"tick_ns":[6173833,4569834,1091750,3414708,991000,928083,90'
    "7459,1054000,1053416,5903125,1047334,1507666,1447875,882375,907834,915916,96"
    "9584,919250,953083,908625,919583,3940584,1206208,1402458,929667,927125,22932"
    "50,920750,892917,910916,5627792,972583,942334,909125,991416,932709,929791,16"
    "28750,947334,951833,923875,5602958,953084,914875,905750,1539125,1132041,1549"
    '500,2324792,908542,923041,891917,5347333,933084,917541,930417,904667]},{"loa'
    'd_after":[5.447265625,4.42529296875,4.18994140625],"load_before":[5.44726562'
    '5,4.42529296875,4.18994140625],"position":1,"repeat":2,"tick_ns":[2188416,64'
    "77042,1186667,1179875,1141375,1256083,1183750,1155208,1127500,6219500,123483"
    "4,5929416,1189917,1247292,1975875,1209583,1101042,1200416,1132917,2168917,11"
    "93541,4527625,1183459,1446833,1179750,1155917,1118208,1692500,1050792,110283"
    "3,1869500,1092333,1104709,1076875,1128875,1130375,1087583,1936792,1022000,10"
    "31333,1030458,7885167,913667,960458,982208,1123167,1002083,1746542,1015042,1"
    '408750,981583,943417,1906916,885792,1001917,1031583,970833]}],"side":"mps-ba'
    'tch-1","tick_kinds":{"decode":{"count":147,"iqr_ns":256667,"max_ns":6477042,'
    '"median_ns":1001000,"min_ns":868042,"p25_ns":923083,"p75_ns":1179750,"p90_ns'
    '":1814292,"ticks_per_pass":49},"prefill":{"count":24,"iqr_ns":3947333,"max_n'
    's":7885167,"median_ns":4128625,"min_ns":1507666,"p25_ns":1742792,"p75_ns":56'
    '90125,"p90_ns":6173833,"ticks_per_pass":8}},"ticks":57,"timed_passes":3,"tok'
    'ens_per_tick":1.0,"tpot":{"count":24,"iqr_ns":265757,"max_ns":1838437,"media'
    'n_ns":1156975,"min_ns":919106,"p25_ns":996316,"p75_ns":1262073,"p90_ns":1553'
    '963},"ttft":{"count":24,"iqr_ns":3947333,"max_ns":7885167,"median_ns":412862'
    '5,"min_ns":1507666,"p25_ns":1742792,"p75_ns":5690125,"p90_ns":6173833},"wall'
    '":{"count":3,"iqr_ns":8117624,"max_ns":95427041,"median_ns":93326417,"min_ns'
    '":87309417,"p25_ns":87309417,"p75_ns":95427041,"p90_ns":95427041}},{"batch_s'
    'ize":2,"device":"mps","e2e":{"count":24,"iqr_ns":9231542,"max_ns":27259625,"'
    'median_ns":15184791,"min_ns":8379875,"p25_ns":11095333,"p75_ns":20326875,"p9'
    '0_ns":22739625},"kv_bytes":28672,"output_tokens":57,"output_tokens_per_secon'
    'd":866.7811902581519,"output_tokens_per_second_range":[864.8407985885312,880'
    '.972732379278],"passes":[{"load_after":[5.447265625,4.42529296875,4.18994140'
    '625],"load_before":[5.447265625,4.42529296875,4.18994140625],"position":4,"r'
    'epeat":0,"tick_ns":[5516583,4782458,2871167,1168375,1124042,1764458,1526667,'
    "1281291,2704584,2490291,1218959,1294583,8296333,2024250,1145750,1109292,1121"
    "167,1096208,2584250,1124708,1101750,1104250,1068375,2966250,7744917,1170083,"
    '2099250,1115542,1144708]},{"load_after":[5.447265625,4.42529296875,4.1899414'
    '0625],"load_before":[5.447265625,4.42529296875,4.18994140625],"position":3,"'
    'repeat":1,"tick_ns":[5311125,5784208,6203042,1478083,2712542,1315125,1408625'
    ",1555958,1490917,3520542,1407875,1478541,3777042,1385625,1414750,1408125,135"
    "6917,1340208,2739292,1278958,1723958,1327834,2150458,2751583,2807750,1930542"
    ',1226958,1196417,1218208]},{"load_after":[5.447265625,4.42529296875,4.189941'
    '40625],"load_before":[5.447265625,4.42529296875,4.18994140625],"position":2,'
    '"repeat":2,"tick_ns":[4629584,5117208,3376042,1276791,1252875,1255500,123137'
    "5,1258084,1253166,2790542,1795833,1385792,7025750,1380042,1271250,2234250,11"
    "98791,1244625,2859250,1930292,1251833,1243084,1193250,2754416,8675834,124479"
    '1,1247875,1261875,1268084]}],"side":"mps-batch-2","tick_kinds":{"decode":{"c'
    'ount":66,"iqr_ns":272709,"max_ns":5784208,"median_ns":1276791,"min_ns":10683'
    '75,"p25_ns":1218208,"p75_ns":1490917,"p90_ns":2150458,"ticks_per_pass":22},"'
    'mixed":{"count":18,"iqr_ns":3448626,"max_ns":8675834,"median_ns":2871167,"mi'
    'n_ns":2490291,"p25_ns":2754416,"p75_ns":6203042,"p90_ns":8296333,"ticks_per_'
    'pass":6},"prefill":{"count":3,"iqr_ns":886999,"max_ns":5516583,"median_ns":5'
    '311125,"min_ns":4629584,"p25_ns":4629584,"p75_ns":5516583,"p90_ns":5516583,"'
    'ticks_per_pass":1}},"ticks":29,"timed_passes":3,"tokens_per_tick":1.96551724'
    '13793103,"tpot":{"count":24,"iqr_ns":692046,"max_ns":5784208,"median_ns":179'
    '0416,"min_ns":1255656,"p25_ns":1499995,"p75_ns":2192041,"p90_ns":4782458},"t'
    'tft":{"count":24,"iqr_ns":2726041,"max_ns":8675834,"median_ns":3520542,"min_'
    'ns":2490291,"p25_ns":2790542,"p75_ns":5516583,"p90_ns":7744917},"wall":{"cou'
    'nt":3,"iqr_ns":1206876,"max_ns":65908084,"median_ns":65760541,"min_ns":64701'
    '208,"p25_ns":64701208,"p75_ns":65908084,"p90_ns":65908084}},{"batch_size":4,'
    '"device":"mps","e2e":{"count":24,"iqr_ns":10591251,"max_ns":37385750,"median'
    '_ns":20064792,"min_ns":8442958,"p25_ns":13997458,"p75_ns":24588709,"p90_ns":'
    '30922250},"kv_bytes":57344,"output_tokens":57,"output_tokens_per_second":143'
    '2.7502835651603,"output_tokens_per_second_range":[1093.7079156304503,1621.44'
    '48080242062],"passes":[{"load_after":[5.447265625,4.42529296875,4.1899414062'
    '5],"load_before":[5.447265625,4.42529296875,4.18994140625],"position":5,"rep'
    'eat":0,"tick_ns":[5829917,4241916,2637542,1169417,1154750,1129666,1086042,16'
    '79792,1135750,6646083,3790833,1251917,1156500,1152125,1091583]},{"load_after'
    '":[5.447265625,4.42529296875,4.18994140625],"load_before":[5.447265625,4.425'
    '29296875,4.18994140625],"position":4,"repeat":1,"tick_ns":[6220166,5116084,7'
    "645833,1388625,1399750,1410625,1391125,1428667,1560083,8138792,8922916,26277"
    '92,1471542,1728666,1665625]},{"load_after":[5.447265625,4.42529296875,4.1899'
    '4140625],"load_before":[5.447265625,4.42529296875,4.18994140625],"position":'
    '3,"repeat":2,"tick_ns":[6739917,5330083,3153584,1308375,1286125,1333875,2117'
    '666,1355750,1277375,7019500,2883167,1333833,1519459,1853666,1271250]}],"side'
    '":"mps-batch-4","tick_kinds":{"decode":{"count":33,"iqr_ns":413708,"max_ns":'
    '5330083,"median_ns":1388625,"min_ns":1086042,"p25_ns":1251917,"p75_ns":16656'
    '25,"p90_ns":2627792,"ticks_per_pass":11},"mixed":{"count":9,"iqr_ns":4492249'
    ',"max_ns":8922916,"median_ns":6646083,"min_ns":2637542,"p25_ns":3153584,"p75'
    '_ns":7645833,"p90_ns":8922916,"ticks_per_pass":3},"prefill":{"count":3,"iqr_'
    'ns":910000,"max_ns":6739917,"median_ns":6220166,"min_ns":5829917,"p25_ns":58'
    '29917,"p75_ns":6739917,"p90_ns":6739917,"ticks_per_pass":1}},"ticks":15,"tim'
    'ed_passes":3,"tokens_per_tick":3.8,"tpot":{"count":24,"iqr_ns":1194632,"max_'
    'ns":5330083,"median_ns":2145354,"min_ns":1163031,"p25_ns":1779359,"p75_ns":2'
    '973991,"p90_ns":4241916},"ttft":{"count":24,"iqr_ns":910000,"max_ns":8922916'
    ',"median_ns":6220166,"min_ns":2637542,"p25_ns":5829917,"p75_ns":6739917,"p90'
    '_ns":8138792},"wall":{"count":3,"iqr_ns":16962458,"max_ns":52116291,"median_'
    'ns":39783625,"min_ns":35153833,"p25_ns":35153833,"p75_ns":52116291,"p90_ns":'
    '52116291}}],"summary":{"checked_passes":24,"devices":["cpu","mps"],"label":"'
    'host-specific in-process serving load-test measurement","load_average_after"'
    ':[5.447265625,4.42529296875,4.18994140625],"load_average_before":[5.44726562'
    '5,4.42529296875,4.18994140625],"measured":true,"mismatched_passes":0,"rows":'
    '[{"batch_size":1,"device":"cpu","e2e_median_ns":991250,"e2e_p90_ns":1579459,'
    '"load_average_first_pass":[5.447265625,4.42529296875,4.18994140625],"load_av'
    'erage_last_pass":[5.447265625,4.42529296875,4.18994140625],"output_tokens_pe'
    'r_second":7650.450128326234,"side":"cpu-batch-1","tpot_median_ns":121848,"tp'
    'ot_p90_ns":154796,"ttft_median_ns":180625,"ttft_p90_ns":232250},{"batch_size'
    '":2,"device":"cpu","e2e_median_ns":1085125,"e2e_p90_ns":1468041,"load_averag'
    'e_first_pass":[5.447265625,4.42529296875,4.18994140625],"load_average_last_p'
    'ass":[5.447265625,4.42529296875,4.18994140625],"output_tokens_per_second":13'
    '696.161470535231,"side":"cpu-batch-2","tpot_median_ns":125364,"tpot_p90_ns":'
    '143979,"ttft_median_ns":263833,"ttft_p90_ns":287292},{"batch_size":4,"device'
    '":"cpu","e2e_median_ns":1208166,"e2e_p90_ns":1809584,"load_average_first_pas'
    's":[5.447265625,4.42529296875,4.18994140625],"load_average_last_pass":[5.447'
    '265625,4.42529296875,4.18994140625],"output_tokens_per_second":23769.3918621'
    '9424,"side":"cpu-batch-4","tpot_median_ns":144554,"tpot_p90_ns":176329,"ttft'
    '_median_ns":276959,"ttft_p90_ns":320833},{"batch_size":1,"device":"mps","e2e'
    '_median_ns":11671375,"e2e_p90_ns":16895916,"load_average_first_pass":[5.4472'
    '65625,4.42529296875,4.18994140625],"load_average_last_pass":[5.447265625,4.4'
    '2529296875,4.18994140625],"output_tokens_per_second":610.7595451778675,"side'
    '":"mps-batch-1","tpot_median_ns":1156975,"tpot_p90_ns":1553963,"ttft_median_'
    'ns":4128625,"ttft_p90_ns":6173833},{"batch_size":2,"device":"mps","e2e_media'
    'n_ns":15184791,"e2e_p90_ns":22739625,"load_average_first_pass":[5.447265625,'
    '4.42529296875,4.18994140625],"load_average_last_pass":[5.447265625,4.4252929'
    '6875,4.18994140625],"output_tokens_per_second":866.7811902581519,"side":"mps'
    '-batch-2","tpot_median_ns":1790416,"tpot_p90_ns":4782458,"ttft_median_ns":35'
    '20542,"ttft_p90_ns":7744917},{"batch_size":4,"device":"mps","e2e_median_ns":'
    '20064792,"e2e_p90_ns":30922250,"load_average_first_pass":[5.447265625,4.4252'
    '9296875,4.18994140625],"load_average_last_pass":[5.447265625,4.42529296875,4'
    '.18994140625],"output_tokens_per_second":1432.7502835651603,"side":"mps-batc'
    'h-4","tpot_median_ns":2145354,"tpot_p90_ns":4241916,"ttft_median_ns":6220166'
    ',"ttft_p90_ns":8138792}],"skipped":{},"timed_passes":18},"timer":"time.perf_'
    'counter_ns","verification":{"cannot_recompute":["the tick_ns of each pass: c'
    "hecked for form, then used for every statistic; the CPU that verifies cannot"
    ' observe them again","the reference outputs: checked for count, length and v'
    'ocabulary, then hashed; the verifier has no model to generate them","the mod'
    "el digest, the reference lead and the token check of each pass: the lead mus"
    't be above zero, the counts complete and the mismatches zero","the environme'
    "nt, the load averages and the elapsed times: checked for form and bounds onl"
    'y"],"recomputed":["the config through its parser, and its digest","the reque'
    'st mix and its digest, from the SHA-256 draw rule","the closed-loop schedule'
    ' of each batch size, with a slot simulation of the verifier\'s own","the para'
    'meter count, with a closed form of the verifier\'s own","the rotation order o'
    'f the timed passes and every pass count","each TTFT, TPOT and end-to-end lat'
    "ency, each nearest-rank statistic, each throughput and its range, and the ti"
    'ck-kind statistics, from the raw tick durations","each cost row from the dec'
    'lared prices, and each model row with the verifier\'s own formulas","the dige'
    'st and the lengths of the reference outputs","the summary and the SHA-256 se'
    'al"]}}'
)


def recorded():
    return json.loads(RECORDED_REPORT_JSON)


def test_the_recorded_report_is_canonical_and_keeps_its_digest():
    report = recorded()

    assert canonical_json_bytes(report).decode("ascii") == RECORDED_REPORT_JSON
    assert report[DIGEST_FIELD] == RECORDED_SHA256


def test_the_recorded_report_verifies_against_its_config():
    summary = verify_report(recorded(), config=recorded_config())

    assert summary["report_sha256"] == RECORDED_SHA256
    assert summary["measured"] is True
    assert summary["scope"] == "local_engine_this_host"
    assert summary["devices"] == ["cpu", "mps"]
    assert summary["skipped"] == {}
    assert summary["timed_passes"] == 18
    assert summary["checked_passes"] == 24
    assert summary["mismatched_passes"] == 0


def test_the_cli_verifies_the_recorded_file(tmp_path, capsys):
    path = tmp_path / "recorded.json"
    path.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")

    assert main(["verify", "--report", str(path)]) == EXIT_OK
    assert capsys.readouterr().out.startswith(
        f"verified_serve_load_measurement={RECORDED_SHA256} devices=cpu,mps"
    )


def test_in_this_recording_each_device_returns_more_tokens_at_a_larger_batch():
    rows = recorded()["summary"]["rows"]

    for device in ("cpu", "mps"):
        rates = [
            row["output_tokens_per_second"] for row in rows if row["device"] == device
        ]
        assert rates == sorted(rates) and len(rates) == 3


def test_a_resealed_edit_of_the_recorded_report_fails(tmp_path):
    report = recorded()
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    edited = copy.deepcopy(unsigned)
    edited["sides"][3]["passes"][0]["tick_ns"][0] += 1
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(seal_report(edited), sort_keys=True))

    with pytest.raises(ServeLoadVerificationError, match="side mps-batch-1"):
        verify_report(seal_report(edited))
    assert main(["verify", "--report", str(path)]) == EXIT_REJECTED
