"""One real Day 89 report from the development host, verified on any host.

``RECORDED_REPORT_JSON`` is the canonical file that ``radix_serve_cli run``
wrote on 2026-12-06 at 11:01 IST under the shared timing lock, on the CPU
and on the Apple GPU of an Apple M3 Pro through MPS.
The ``uptime`` command printed load averages of 3.97, 4.99 and 4.33 before
the run and 4.13, 5.01 and 4.34 after it, from other jobs. The run is short:
a seeded 2-layer decoder of 22,272 parameters, four workloads of 4 requests,
batch size 2, and one warmup and three timed passes of each of 24 sides. So
its times describe that moment only. The report is here to be verified, also
on a host without torch or MPS. The verifier needs no model and no device,
and no test here reads the platform or the torch version of the host.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey.memory_access_plan import canonical_json_bytes
from ai_journey.memory_access_report import DIGEST_FIELD, seal_report
from ai_journey.radix_serve_cli import EXIT_OK, EXIT_REJECTED, main
from ai_journey.radix_serve_config import parse_config
from ai_journey.radix_serve_io import load_report
from ai_journey.radix_serve_verify import RadixServeVerificationError, verify_report
from test_radix_serve_config import pinned_mapping

ROOT = Path(__file__).resolve().parents[1]
# The report seal of the recorded report: its report_sha256 field, the SHA-256
# of its canonical JSON without that field. It is not a SHA-256 of a file.
RECORDED_SHA256 = "7b8c30fc0754be6bfac9a7d93d60170962b6b438b5696954db87336d68d2b4ea"
EDITED_SIDE = "mps-shared-system-prompt-reuse-lpm-batch-2"


def recorded_mapping():
    """The pinned config with the changes of the recorded run, and no others."""

    data = pinned_mapping()
    data["name"] = "day-89-radix-serve-recorded"
    data["model"].update(
        vocab_size=64,
        block_size=32,
        embedding_dim=32,
        head_count=4,
        layer_count=2,
        feed_forward_expansion=2,
    )
    data["workloads"].update(
        {
            "shared-system-prompt": {
                "requests": 4,
                "system_tokens": 12,
                "user_tokens": [2, 4],
                "output_tokens": [2, 3],
            },
            "multi-turn-chat": {
                "conversations": 2,
                "turns": 2,
                "first_user_tokens": [3, 5],
                "user_tokens": [2, 3],
                "output_tokens": [2, 3],
            },
            "few-shot": {
                "requests": 4,
                "templates": 2,
                "instruction_tokens": 3,
                "examples": 2,
                "example_tokens": [2, 3],
                "query_tokens": [2, 3],
                "output_tokens": [2, 3],
            },
            "control": {
                "requests": 4,
                "prompt_tokens": [4, 10],
                "output_tokens": [2, 3],
            },
        }
    )
    data["cache"]["capacity_tokens"] = 24
    data["load"].update(
        batch_sizes=[2],
        devices=["cpu", "mps"],
        cpu_threads=1,
        warmup=1,
        repeats=3,
        max_runtime_seconds=120,
    )
    return data


def recorded_config():
    return parse_config(recorded_mapping())


# The canonical report of that run, byte for byte, without its final newline.
RECORDED_REPORT_JSON = (
    '{"checks":{"checked_passes":96,"checked_sequences":384,"mismatched_sequences'
    '":0,"timed_passes":72,"warmup_passes":24},"config":{"cache":{"capacity_token'
    's":24},"load":{"batch_sizes":[2],"cpu_threads":1,"devices":["cpu","mps"],"ma'
    'x_runtime_seconds":120,"repeats":3,"warmup":1},"model":{"block_size":32,"emb'
    'edding_dim":32,"feed_forward_expansion":2,"head_count":4,"layer_count":2,"se'
    'ed":89,"vocab_size":64},"name":"day-89-radix-serve-recorded","schema_version'
    '":1,"statement":"A timed lab of prefix KV reuse on the local serving path of'
    " this repository. A radix tree keyed by token ids keeps the KV tensors of co"
    "mputed prefixes, and a hit prefills only the uncached suffix. It serves a se"
    "eded, untrained decoder on the CPU, and on the Apple GPU through MPS when to"
    "rch reports MPS. It runs no reuse, reuse in arrival order and reuse in longe"
    "st-shared-prefix-first order. Every time is a measurement of the host that r"
    'uns it. No SGLang, vLLM, CUDA, NVIDIA GPU or cloud instance runs.","workload'
    's":{"control":{"output_tokens":[2,3],"prompt_tokens":[4,10],"requests":4},"f'
    'ew-shot":{"example_tokens":[2,3],"examples":2,"instruction_tokens":3,"output'
    '_tokens":[2,3],"query_tokens":[2,3],"requests":4,"templates":2},"multi-turn-'
    'chat":{"conversations":2,"first_user_tokens":[3,5],"output_tokens":[2,3],"tu'
    'rns":2,"user_tokens":[2,3]},"seed":89,"shared-system-prompt":{"output_tokens'
    '":[2,3],"requests":4,"system_tokens":12,"user_tokens":[2,4]}}},"config_sha25'
    '6":"067b263c2d19b653df9804c8f039bf450f227edd9481219cffde06efd22a9bda","devic'
    'es":{"cpu_threads":1,"run":["cpu","mps"],"skipped":{}},"environment":{"cpu_c'
    'ount":11,"numpy_version":"1.26.4","platform_machine":"arm64","platform_syste'
    'm":"Darwin","python_implementation":"CPython","python_version":"3.11.14","to'
    'rch_version":"2.15.0"},"evidence_boundary":{"cloud_instance_used":false,"cud'
    'a_used":false,"host_specific":true,"http_server_used":false,"local_engine_th'
    'is_host":true,"nvidia_gpu_used":false,"portable_performance_claim":false,"pr'
    'oduction_claim":false,"sglang_used":false,"statement":"These are wall-clock '
    "times of the batched decode loop of this repository with and without prefix "
    "KV reuse, in one Python process on the host that made this report, at the re"
    "corded load averages. The model is a seeded, untrained decoder, so its token"
    "s are not text. No SGLang, vLLM, HTTP server, tokenizer, CUDA, NVIDIA GPU or"
    " cloud instance ran. The radix tree, the scheduler and the engine are code o"
    'f this repository, not the code of either project.","tokenizer_used":false,"'
    'trained_model":false,"vllm_used":false},"explanations":[{"baseline_prefill_t'
    'okens_mean":23.0,"baseline_ttft_mean_ns":475437.5833333333,"batch_size":2,"d'
    'evice":"cpu","measured_change_ns":-42000.083333333336,"mode":"reuse-fcfs","p'
    'redicted_change_ns":-19806.295432458697,"prefill_tokens_mean":17.0,"residual'
    '_ns":-22193.787900874635,"saved_prefill_tokens_mean":6.0,"ttft_mean_ns":4334'
    '37.5,"workload":"shared-system-prompt"},{"baseline_prefill_tokens_mean":23.0'
    ',"baseline_ttft_mean_ns":475437.5833333333,"batch_size":2,"device":"cpu","me'
    'asured_change_ns":-77003.66666666667,"mode":"reuse-lpm","predicted_change_ns'
    '":-19806.295432458697,"prefill_tokens_mean":17.0,"residual_ns":-57197.371234'
    '20797,"saved_prefill_tokens_mean":6.0,"ttft_mean_ns":398433.9166666667,"work'
    'load":"shared-system-prompt"},{"baseline_prefill_tokens_mean":7.75,"baseline'
    '_ttft_mean_ns":338375.25,"batch_size":2,"device":"cpu","measured_change_ns":'
    '12805.416666666666,"mode":"reuse-fcfs","predicted_change_ns":-8252.623096857'
    '791,"prefill_tokens_mean":5.25,"residual_ns":21058.03976352446,"saved_prefil'
    'l_tokens_mean":2.5,"ttft_mean_ns":351180.6666666667,"workload":"multi-turn-c'
    'hat"},{"baseline_prefill_tokens_mean":7.75,"baseline_ttft_mean_ns":338375.25'
    ',"batch_size":2,"device":"cpu","measured_change_ns":10270.833333333334,"mode'
    '":"reuse-lpm","predicted_change_ns":-8252.623096857791,"prefill_tokens_mean"'
    ':5.25,"residual_ns":18523.456430191123,"saved_prefill_tokens_mean":2.5,"ttft'
    '_mean_ns":348646.0833333333,"workload":"multi-turn-chat"},{"baseline_prefill'
    '_tokens_mean":21.0,"baseline_ttft_mean_ns":319076.3333333333,"batch_size":2,'
    '"device":"cpu","measured_change_ns":1409.6666666666667,"mode":"reuse-fcfs","'
    'predicted_change_ns":-26408.39390994493,"prefill_tokens_mean":13.0,"residual'
    '_ns":27818.0605766116,"saved_prefill_tokens_mean":8.0,"ttft_mean_ns":320486.'
    '0,"workload":"few-shot"},{"baseline_prefill_tokens_mean":21.0,"baseline_ttft'
    '_mean_ns":319076.3333333333,"batch_size":2,"device":"cpu","measured_change_n'
    's":-7041.5,"mode":"reuse-lpm","predicted_change_ns":-26408.39390994493,"pref'
    'ill_tokens_mean":13.0,"residual_ns":19366.89390994493,"saved_prefill_tokens_'
    'mean":8.0,"ttft_mean_ns":312034.8333333333,"workload":"few-shot"},{"baseline'
    '_prefill_tokens_mean":11.25,"baseline_ttft_mean_ns":343524.5,"batch_size":2,'
    '"device":"cpu","measured_change_ns":16583.333333333332,"mode":"reuse-fcfs","'
    'predicted_change_ns":0.0,"prefill_tokens_mean":11.25,"residual_ns":16583.333'
    '333333332,"saved_prefill_tokens_mean":0.0,"ttft_mean_ns":360107.8333333333,"'
    'workload":"control"},{"baseline_prefill_tokens_mean":11.25,"baseline_ttft_me'
    'an_ns":343524.5,"batch_size":2,"device":"cpu","measured_change_ns":15055.416'
    '666666666,"mode":"reuse-lpm","predicted_change_ns":0.0,"prefill_tokens_mean"'
    ':11.25,"residual_ns":15055.416666666666,"saved_prefill_tokens_mean":0.0,"ttf'
    't_mean_ns":358579.9166666667,"workload":"control"},{"baseline_prefill_tokens'
    '_mean":23.0,"baseline_ttft_mean_ns":7022124.916666667,"batch_size":2,"device'
    '":"mps","measured_change_ns":-2552680.6666666665,"mode":"reuse-fcfs","predic'
    'ted_change_ns":144439.43537414967,"prefill_tokens_mean":17.0,"residual_ns":-'
    '2697120.102040816,"saved_prefill_tokens_mean":6.0,"ttft_mean_ns":4469444.25,'
    '"workload":"shared-system-prompt"},{"baseline_prefill_tokens_mean":23.0,"bas'
    'eline_ttft_mean_ns":7022124.916666667,"batch_size":2,"device":"mps","measure'
    'd_change_ns":-4279145.666666667,"mode":"reuse-lpm","predicted_change_ns":144'
    '439.43537414967,"prefill_tokens_mean":17.0,"residual_ns":-4423585.102040816,'
    '"saved_prefill_tokens_mean":6.0,"ttft_mean_ns":2742979.25,"workload":"shared'
    '-system-prompt"},{"baseline_prefill_tokens_mean":7.75,"baseline_ttft_mean_ns'
    '":6252027.666666667,"batch_size":2,"device":"mps","measured_change_ns":-1856'
    '968.75,"mode":"reuse-fcfs","predicted_change_ns":60183.09807256236,"prefill_'
    'tokens_mean":5.25,"residual_ns":-1917151.8480725624,"saved_prefill_tokens_me'
    'an":2.5,"ttft_mean_ns":4395058.916666667,"workload":"multi-turn-chat"},{"bas'
    'eline_prefill_tokens_mean":7.75,"baseline_ttft_mean_ns":6252027.666666667,"b'
    'atch_size":2,"device":"mps","measured_change_ns":-3778972.0833333335,"mode":'
    '"reuse-lpm","predicted_change_ns":60183.09807256236,"prefill_tokens_mean":5.'
    '25,"residual_ns":-3839155.181405896,"saved_prefill_tokens_mean":2.5,"ttft_me'
    'an_ns":2473055.5833333335,"workload":"multi-turn-chat"},{"baseline_prefill_t'
    'okens_mean":21.0,"baseline_ttft_mean_ns":5387708.166666667,"batch_size":2,"d'
    'evice":"mps","measured_change_ns":-1542847.0,"mode":"reuse-fcfs","predicted_'
    'change_ns":192585.91383219956,"prefill_tokens_mean":13.0,"residual_ns":-1735'
    '432.9138321995,"saved_prefill_tokens_mean":8.0,"ttft_mean_ns":3844861.166666'
    '6665,"workload":"few-shot"},{"baseline_prefill_tokens_mean":21.0,"baseline_t'
    'tft_mean_ns":5387708.166666667,"batch_size":2,"device":"mps","measured_chang'
    'e_ns":-3347298.5,"mode":"reuse-lpm","predicted_change_ns":192585.91383219956'
    ',"prefill_tokens_mean":13.0,"residual_ns":-3539884.4138321998,"saved_prefill'
    '_tokens_mean":8.0,"ttft_mean_ns":2040409.6666666667,"workload":"few-shot"},{'
    '"baseline_prefill_tokens_mean":11.25,"baseline_ttft_mean_ns":5600218.75,"bat'
    'ch_size":2,"device":"mps","measured_change_ns":-3261920.0,"mode":"reuse-fcfs'
    '","predicted_change_ns":0.0,"prefill_tokens_mean":11.25,"residual_ns":-32619'
    '20.0,"saved_prefill_tokens_mean":0.0,"ttft_mean_ns":2338298.75,"workload":"c'
    'ontrol"},{"baseline_prefill_tokens_mean":11.25,"baseline_ttft_mean_ns":56002'
    '18.75,"batch_size":2,"device":"mps","measured_change_ns":-3256055.4166666665'
    ',"mode":"reuse-lpm","predicted_change_ns":0.0,"prefill_tokens_mean":11.25,"r'
    'esidual_ns":-3256055.4166666665,"saved_prefill_tokens_mean":0.0,"ttft_mean_n'
    's":2344163.3333333335,"workload":"control"}],"fits":[{"batch_size":2,"device'
    '":"cpu","intercept_ns":317111.8911564626,"points":48,"r_squared":0.102051461'
    '39644378,"slope_ns_per_token":3301.0492387431163},{"batch_size":2,"device":"'
    'mps","intercept_ns":6444673.392857143,"points":48,"r_squared":0.021352577992'
    '57555,"slope_ns_per_token":-24073.239229024945}],"host_load":{"after":[4.131'
    '8359375,5.00830078125,4.34033203125],"before":[3.9697265625,4.99169921875,4.'
    '33056640625],"source":"os.getloadavg(): the 1, 5 and 15 minute load averages'
    " that uptime prints, read before and after the run and before and after each"
    ' timed pass"},"kind":"radix_serve_lab","label":"host-specific in-process pre'
    'fix KV reuse measurement","measured":true,"measurement_scope":"local_engine_'
    'this_host","memory_boundary":"tree_peak_bytes and tree_final_bytes are the s'
    "torage bytes of the tree tensors after the busiest and the last tick of the "
    "memory pass, and they must equal the cached tokens times kv_bytes_per_token."
    " full_recompute_bytes is the KV that a pass without reuse computes for its p"
    "rompts. On MPS, the allocator readings include every live tensor, with the m"
    "odel, the slots and its own rounding. These numbers cannot show a shared pag"
    "ed pool: here a hit is a copy, so a running request holds its prefix twice, "
    "once in the tree and once in its slot. They cannot show allocator fragmentat"
    'ion, prefill activations, process RSS or any GPU server.","method":{"chat":"'
    "chat c, turn t: the user message and the output length are the Day 87 draws "
    "of prefix_cache_workload.MultiTurnChat; the prompt is the history of chat c "
    "and then the user message; the history is every earlier prompt and the outpu"
    't that the model returned for it; turn t waits for turn t-1","check":"after '
    "the clock stops, every warmup and timed pass must return each output equal t"
    "o the reference token for token, and its admissions, hits and tree token cou"
    "nts must equal the plan; the model weights must keep their SHA-256 (transfor"
    'mer_lab.model_fingerprint) on every device","control":"control request i: th'
    "e prompt is (i,) + draw_tokens(seed, 'control:prompt:{i}', n - 1, vocab) wit"
    "h n = prompt_tokens.draw(seed, 'control:prompt:{i}-length'), and the output "
    'length is output_tokens.draw(seed, \'control:output:{i}-length\')","engine":"r'
    "adix_serve_engine.RadixSlotEngine: the Day 87 SlotEngine with all slots in o"
    "ne tensor (layers, 2, B, heads, slot_tokens, head_dim); a hit copies the KV "
    "of each tree edge into the slot; prefill_from runs the suffix from the hit o"
    "n, writes its KV into the slot, and attends to every key of the slot up to e"
    'ach position; the decode step and the argmax are those of Day 87","explain":'
    '"for each reuse side: measured_change = mean ttft - mean ttft of the no-reus'
    "e side of the same device, workload and batch size; predicted_change = slope"
    " * (mean x - mean x of that no-reuse side); residual = measured_change - pre"
    'dicted_change; means are exact before the last division","fit":"per device a'
    "nd batch size, ordinary least squares over the no-reuse sides of all workloa"
    "ds, one point for each request of each timed pass: x = prefill tokens of the"
    " admission tick, y = ttft_ns; exact integer sums, slope = (n Sxy - Sx Sy) / "
    "(n Sxx - Sx^2), intercept = (Sy - slope Sx) / n, r_squared = (n Sxy - Sx Sy)"
    '^2 / ((n Sxx - Sx^2)(n Syy - Sy^2))","load":"os.getloadavg(): the 1, 5 and 1'
    "5 minute load averages that uptime prints, read before and after the run and"
    ' before and after each timed pass","margin":"serve_load_engine.reference_mar'
    "gin of each workload: the smallest lead of a reference token over the larges"
    "t other logit, from one full forward pass of the CPU model; the run stops be"
    'fore its first pass when a lead is not above zero","memory":"the first warmu'
    "p pass of each side runs after gc.collect() and reads, after each tick, the "
    "storage bytes of every tree tensor (Tensor.untyped_storage().nbytes()) and, "
    "on MPS, torch.mps.current_allocated_memory(), once before its first tick too"
    '","metrics":"with E[t] the end of tick t from the pass start and E[-1] = 0, '
    "a request admitted at tick a with its last token at tick c and n output toke"
    "ns has ttft_ns = E[a] - E[a - 1], tpot_ns = (E[c] - E[a]) // (n - 1) and e2e"
    '_ns = E[c] - E[a - 1]; each side pools every request of its timed passes","o'
    'rder":"no-reuse and reuse-fcfs admit the ready requests in queue order; reus'
    "e-lpm admits them in order of tree.longest_prefix(prompt[:-1]), longest firs"
    "t, then in queue order; a chat turn is ready in the tick after its previous "
    'turn returns its last token","pass":"a tick runs the scheduler, the decode s'
    "tep, the copies of each hit, the prefill and the tree inserts, then copies t"
    "he new tokens to host memory with Tensor.tolist(), which waits for the devic"
    "e; the clock reads time.perf_counter_ns() at the start of each pass and afte"
    "r each tick; each pass starts with an empty tree, runs with gc.disable() as "
    'timeit does, and frees its tree when it ends","rates":"output_tokens_per_sec'
    "ond = output_tokens * 10**9 / median wall_ns of the timed passes, one divisi"
    "on of exact integers; the range uses the p75 (slower) and the p25 (faster) w"
    'all_ns","reference":"serve_load_engine.reference_outputs: transformer_cache.'
    "generate_cached(model, prompt, new_tokens=n, top_k=1, seed=0) on the CPU, on"
    "e request at a time, with no prefix reuse; every warmup and timed pass must "
    'return each output equal to it token for token","rotation":"each side runs i'
    "ts warmup passes first, untimed, in side order, and the first of them reads "
    "the memory; then repeat r visits the sides in side order shifted by r: side "
    '(r + k) mod S for k = 0 .. S - 1","statistics":"nearest rank: sorted samples'
    "[ceil(p * n / 100) - 1] for p in 25, 50, 75 and 90; median is p50 and IQR is"
    ' p75 - p25; no interpolation","tick":"a tick decodes the requests that ran b'
    "efore it, then admits ready requests into the lowest free slots and prefills"
    " each prompt from its hit on; at its end the tree inserts each admitted prom"
    "pt, in admission order, then each finished prompt and output but for its las"
    't token, in request order; a hit is tree.match(prompt[:-1])","tree":"radix t'
    "ree keyed by token ids; each match and insert takes the next stamp and stamp"
    "s every token of its path, splitting an edge where the path ends inside it; "
    "longest_prefix reads only; after each insert, while the tree holds more than"
    " capacity_tokens, it cuts tokens from the end of the leaf with the oldest st"
    'amp"},"model":{"dtype":"float32","kv_bytes_per_token":512,"model_sha256":"f9'
    '08dae2521374830207db9cdf0deb79059f01ed3bcf5936be8daad055e2e224","parameter_c'
    'ount":22272},"percentile_method":"nearest rank: sorted samples[ceil(p * n / '
    "100) - 1] for p in 25, 50, 75 and 90; median is p50 and IQR is p75 - p25; no"
    ' interpolation","report_sha256":"7b8c30fc0754be6bfac9a7d93d60170962b6b438b56'
    '96954db87336d68d2b4ea","run":{"elapsed_ns":2570929000,"max_runtime_ns":12000'
    '0000000},"runner":"radix_serve_bench.run_bench","schema_version":1,"sides":['
    '{"admission_prefill_tokens_mean":23.0,"batch_size":2,"device":"cpu","e2e":{"'
    'count":12,"iqr_ns":323542,"max_ns":1306000,"median_ns":826458,"min_ns":60608'
    '4,"p25_ns":620625,"p75_ns":944167,"p90_ns":1089459},"hit_rate":0.0,"kv":{"co'
    'mputed_bytes":31232,"device_allocated_bytes":null,"full_recompute_bytes":312'
    '32,"reused_bytes":0,"tree_final_bytes":0,"tree_peak_bytes":0},"mode":"no-reu'
    'se","output_tokens":9,"output_tokens_per_second":5271.120060301613,"output_t'
    'okens_per_second_range":[4621.606008087811,5355.679608963979],"passes":[{"lo'
    'ad_after":[3.9697265625,4.99169921875,4.33056640625],"load_before":[3.969726'
    '5625,4.99169921875,4.33056640625],"position":0,"repeat":0,"tick_ns":[614458,'
    '212000,479542,464625,176750]},{"load_after":[4.1318359375,5.00830078125,4.34'
    '033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"positio'
    'n":23,"repeat":1,"tick_ns":[438417,197167,453875,445750,172208]},{"load_afte'
    'r":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.'
    '00830078125,4.34033203125],"position":22,"repeat":2,"tick_ns":[431250,189375'
    ',453750,439459,166625]}],"plan":{"computed_prefill_tokens":61,"evicted_token'
    's":0,"final_cached_tokens":0,"hit_tokens":0,"inserted_tokens":0,"peak_cached'
    '_tokens":0,"prompt_tokens":61,"requests_with_hits":0,"ticks":5},"side":"cpu-'
    'shared-system-prompt-no-reuse-batch-2","slot_kv_bytes":19456,"tick_kinds":{"'
    'decode":{"count":6,"iqr_ns":24959,"max_ns":212000,"median_ns":176750,"min_ns'
    '":166625,"p25_ns":172208,"p75_ns":197167,"p90_ns":212000,"ticks_per_pass":2}'
    ',"mixed":{"count":6,"iqr_ns":18875,"max_ns":479542,"median_ns":453750,"min_n'
    's":439459,"p25_ns":445750,"p75_ns":464625,"p90_ns":479542,"ticks_per_pass":2'
    '},"prefill":{"count":3,"iqr_ns":183208,"max_ns":614458,"median_ns":438417,"m'
    'in_ns":431250,"p25_ns":431250,"p75_ns":614458,"p90_ns":614458,"ticks_per_pas'
    's":1}},"ticks":5,"timed_passes":3,"tokens_per_tick":1.8,"tpot":{"count":12,"'
    'iqr_ns":169021,"max_ns":464625,"median_ns":212000,"min_ns":166625,"p25_ns":1'
    '76750,"p75_ns":345771,"p90_ns":445750},"ttft":{"count":12,"iqr_ns":26208,"ma'
    'x_ns":614458,"median_ns":445750,"min_ns":431250,"p25_ns":438417,"p75_ns":464'
    '625,"p90_ns":614458},"ttft_mean_ns":475437.5833333333,"wall":{"count":3,"iqr'
    '_ns":266916,"max_ns":1947375,"median_ns":1707417,"min_ns":1680459,"p25_ns":1'
    '680459,"p75_ns":1947375,"p90_ns":1947375},"workload":"shared-system-prompt"}'
    ',{"admission_prefill_tokens_mean":17.0,"batch_size":2,"device":"cpu","e2e":{'
    '"count":12,"iqr_ns":323625,"max_ns":1225458,"median_ns":757791,"min_ns":5410'
    '83,"p25_ns":603875,"p75_ns":927500,"p90_ns":1015042},"hit_rate":0.3934426229'
    '5081966,"kv":{"computed_bytes":18944,"device_allocated_bytes":null,"full_rec'
    'ompute_bytes":31232,"reused_bytes":12288,"tree_final_bytes":12288,"tree_peak'
    '_bytes":12288},"mode":"reuse-fcfs","output_tokens":9,"output_tokens_per_seco'
    'nd":5478.894992107347,"output_tokens_per_second_range":[4783.206480925901,57'
    '49.880210828941],"passes":[{"load_after":[3.9697265625,4.99169921875,4.33056'
    '640625],"load_before":[3.9697265625,4.99169921875,4.33056640625],"position":'
    '1,"repeat":0,"tick_ns":[380042,192708,442292,447583,180042]},{"load_after":['
    '4.1318359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.0083'
    '0078125,4.34033203125],"position":0,"repeat":1,"tick_ns":[531833,225958,4676'
    '67,459833,196292]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],'
    '"load_before":[4.1318359375,5.00830078125,4.34033203125],"position":23,"repe'
    'at":2,"tick_ns":[357750,183333,420292,424333,179542]}],"plan":{"computed_pre'
    'fill_tokens":37,"evicted_tokens":6,"final_cached_tokens":24,"hit_tokens":24,'
    '"inserted_tokens":30,"peak_cached_tokens":24,"prompt_tokens":61,"requests_wi'
    'th_hits":2,"ticks":5},"side":"cpu-shared-system-prompt-reuse-fcfs-batch-2","'
    'slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":6,"iqr_ns":16250,"max_n'
    's":225958,"median_ns":183333,"min_ns":179542,"p25_ns":180042,"p75_ns":196292'
    ',"p90_ns":225958,"ticks_per_pass":2},"mixed":{"count":6,"iqr_ns":35500,"max_'
    'ns":467667,"median_ns":442292,"min_ns":420292,"p25_ns":424333,"p75_ns":45983'
    '3,"p90_ns":467667,"ticks_per_pass":2},"prefill":{"count":3,"iqr_ns":174083,"'
    'max_ns":531833,"median_ns":380042,"min_ns":357750,"p25_ns":357750,"p75_ns":5'
    '31833,"p90_ns":531833,"ticks_per_pass":1}},"ticks":5,"timed_passes":3,"token'
    's_per_tick":1.8,"tpot":{"count":12,"iqr_ns":163479,"max_ns":459833,"median_n'
    's":225958,"min_ns":179542,"p25_ns":183333,"p75_ns":346812,"p90_ns":447583},"'
    'ttft":{"count":12,"iqr_ns":79791,"max_ns":531833,"median_ns":424333,"min_ns"'
    ':357750,"p25_ns":380042,"p75_ns":459833,"p90_ns":531833},"ttft_mean_ns":4334'
    '37.5,"wall":{"count":3,"iqr_ns":316333,"max_ns":1881583,"median_ns":1642667,'
    '"min_ns":1565250,"p25_ns":1565250,"p75_ns":1881583,"p90_ns":1881583},"worklo'
    'ad":"shared-system-prompt"},{"admission_prefill_tokens_mean":17.0,"batch_siz'
    'e":2,"device":"cpu","e2e":{"count":12,"iqr_ns":329250,"max_ns":981250,"media'
    'n_ns":654708,"min_ns":550042,"p25_ns":557208,"p75_ns":886458,"p90_ns":975542'
    '},"hit_rate":0.39344262295081966,"kv":{"computed_bytes":18944,"device_alloca'
    'ted_bytes":null,"full_recompute_bytes":31232,"reused_bytes":12288,"tree_fina'
    'l_bytes":12288,"tree_peak_bytes":12288},"mode":"reuse-lpm","output_tokens":9'
    ',"output_tokens_per_second":5628.077855076996,"output_tokens_per_second_rang'
    'e":[5548.2777221237575,5668.545054540851],"passes":[{"load_after":[3.9697265'
    '625,4.99169921875,4.33056640625],"load_before":[3.9697265625,4.99169921875,4'
    '.33056640625],"position":2,"repeat":0,"tick_ns":[363000,187042,417375,469083'
    ',185625]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_bef'
    'ore":[4.1318359375,5.00830078125,4.34033203125],"position":1,"repeat":1,"tic'
    'k_ns":[365666,191542,424042,435208,182667]},{"load_after":[4.1318359375,5.00'
    '830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.3403320'
    '3125],"position":0,"repeat":2,"tick_ns":[361292,189625,424625,430958,181209]'
    '}],"plan":{"computed_prefill_tokens":37,"evicted_tokens":6,"final_cached_tok'
    'ens":24,"hit_tokens":24,"inserted_tokens":30,"peak_cached_tokens":24,"prompt'
    '_tokens":61,"requests_with_hits":2,"ticks":5},"side":"cpu-shared-system-prom'
    'pt-reuse-lpm-batch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":'
    '6,"iqr_ns":6958,"max_ns":191542,"median_ns":185625,"min_ns":181209,"p25_ns":'
    '182667,"p75_ns":189625,"p90_ns":191542,"ticks_per_pass":2},"mixed":{"count":'
    '6,"iqr_ns":11166,"max_ns":469083,"median_ns":424625,"min_ns":417375,"p25_ns"'
    ':424042,"p75_ns":435208,"p90_ns":469083,"ticks_per_pass":2},"prefill":{"coun'
    't":3,"iqr_ns":4374,"max_ns":365666,"median_ns":363000,"min_ns":361292,"p25_n'
    's":361292,"p75_ns":365666,"p90_ns":365666,"ticks_per_pass":1}},"ticks":5,"ti'
    'med_passes":3,"tokens_per_tick":1.8,"tpot":{"count":12,"iqr_ns":122167,"max_'
    'ns":469083,"median_ns":191542,"min_ns":181209,"p25_ns":185625,"p75_ns":30779'
    '2,"p90_ns":435208},"ttft":{"count":12,"iqr_ns":61625,"max_ns":469083,"median'
    '_ns":365666,"min_ns":361292,"p25_ns":363000,"p75_ns":424625,"p90_ns":435208}'
    ',"ttft_mean_ns":398433.9166666667,"wall":{"count":3,"iqr_ns":34416,"max_ns":'
    '1622125,"median_ns":1599125,"min_ns":1587709,"p25_ns":1587709,"p75_ns":16221'
    '25,"p90_ns":1622125},"workload":"shared-system-prompt"},{"admission_prefill_'
    'tokens_mean":7.75,"batch_size":2,"device":"cpu","e2e":{"count":12,"iqr_ns":3'
    '82500,"max_ns":851917,"median_ns":753125,"min_ns":430875,"p25_ns":444875,"p7'
    '5_ns":827375,"p90_ns":844042},"hit_rate":0.0,"kv":{"computed_bytes":12288,"d'
    'evice_allocated_bytes":null,"full_recompute_bytes":12288,"reused_bytes":0,"t'
    'ree_final_bytes":0,"tree_peak_bytes":0},"mode":"no-reuse","output_tokens":10'
    ',"output_tokens_per_second":6292.109945812349,"output_tokens_per_second_rang'
    'e":[6230.366557386037,6425.876232483061],"passes":[{"load_after":[3.96972656'
    '25,4.99169921875,4.33056640625],"load_before":[3.9697265625,4.99169921875,4.'
    '33056640625],"position":3,"repeat":0,"tick_ns":[272709,172166,407042,423167,'
    '166416,163542]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"lo'
    'ad_before":[4.1318359375,5.00830078125,4.34033203125],"position":2,"repeat":'
    '1,"tick_ns":[269417,172708,401917,418083,165709,161458]},{"load_after":[4.13'
    '18359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078'
    '125,4.34033203125],"position":1,"repeat":2,"tick_ns":[261792,169083,396500,4'
    '05958,163084,159791]}],"plan":{"computed_prefill_tokens":24,"evicted_tokens"'
    ':0,"final_cached_tokens":0,"hit_tokens":0,"inserted_tokens":0,"peak_cached_t'
    'okens":0,"prompt_tokens":24,"requests_with_hits":0,"ticks":6},"side":"cpu-mu'
    'lti-turn-chat-no-reuse-batch-2","slot_kv_bytes":19456,"tick_kinds":{"decode"'
    ':{"count":9,"iqr_ns":5999,"max_ns":172708,"median_ns":165709,"min_ns":159791'
    ',"p25_ns":163084,"p75_ns":169083,"p90_ns":172708,"ticks_per_pass":3},"mixed"'
    ':{"count":6,"iqr_ns":16166,"max_ns":423167,"median_ns":405958,"min_ns":39650'
    '0,"p25_ns":401917,"p75_ns":418083,"p90_ns":423167,"ticks_per_pass":2},"prefi'
    'll":{"count":3,"iqr_ns":10917,"max_ns":272709,"median_ns":269417,"min_ns":26'
    '1792,"p25_ns":261792,"p75_ns":272709,"p90_ns":272709,"ticks_per_pass":1}},"t'
    'icks":6,"timed_passes":3,"tokens_per_tick":1.6666666666666667,"tpot":{"count'
    '":12,"iqr_ns":124625,"max_ns":423167,"median_ns":172708,"min_ns":161437,"p25'
    '_ns":164979,"p75_ns":289604,"p90_ns":418083},"ttft":{"count":12,"iqr_ns":136'
    '541,"max_ns":423167,"median_ns":272709,"min_ns":261792,"p25_ns":269417,"p75_'
    'ns":405958,"p90_ns":418083},"ttft_mean_ns":338375.25,"wall":{"count":3,"iqr_'
    'ns":48834,"max_ns":1605042,"median_ns":1589292,"min_ns":1556208,"p25_ns":155'
    '6208,"p75_ns":1605042,"p90_ns":1605042},"workload":"multi-turn-chat"},{"admi'
    'ssion_prefill_tokens_mean":5.25,"batch_size":2,"device":"cpu","e2e":{"count"'
    ':12,"iqr_ns":377749,"max_ns":888459,"median_ns":762708,"min_ns":461000,"p25_'
    'ns":466709,"p75_ns":844458,"p90_ns":881459},"hit_rate":0.4166666666666667,"k'
    'v":{"computed_bytes":7168,"device_allocated_bytes":null,"full_recompute_byte'
    's":12288,"reused_bytes":5120,"tree_final_bytes":10240,"tree_peak_bytes":1024'
    '0},"mode":"reuse-fcfs","output_tokens":10,"output_tokens_per_second":6114.02'
    '41039286275,"output_tokens_per_second_range":[6056.322588811428,6157.0023279'
    '6258],"passes":[{"load_after":[3.9697265625,4.99169921875,4.33056640625],"lo'
    'ad_before":[3.9697265625,4.99169921875,4.33056640625],"position":4,"repeat":'
    '0,"tick_ns":[285417,181292,421750,422708,167625,172375]},{"load_after":[4.13'
    '18359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078'
    '125,4.34033203125],"position":3,"repeat":1,"tick_ns":[277834,183166,420459,4'
    '17250,165208,171667]},{"load_after":[4.1318359375,5.00830078125,4.3403320312'
    '5],"load_before":[4.1318359375,5.00830078125,4.34033203125],"position":2,"re'
    'peat":2,"tick_ns":[289833,176459,412458,413375,163708,168334]}],"plan":{"com'
    'puted_prefill_tokens":14,"evicted_tokens":0,"final_cached_tokens":20,"hit_to'
    'kens":10,"inserted_tokens":20,"peak_cached_tokens":20,"prompt_tokens":24,"re'
    'quests_with_hits":2,"ticks":6},"side":"cpu-multi-turn-chat-reuse-fcfs-batch-'
    '2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":9,"iqr_ns":8834,"ma'
    'x_ns":183166,"median_ns":171667,"min_ns":163708,"p25_ns":167625,"p75_ns":176'
    '459,"p90_ns":183166,"ticks_per_pass":3},"mixed":{"count":6,"iqr_ns":8375,"ma'
    'x_ns":422708,"median_ns":417250,"min_ns":412458,"p25_ns":413375,"p75_ns":421'
    '750,"p90_ns":422708,"ticks_per_pass":2},"prefill":{"count":3,"iqr_ns":11999,'
    '"max_ns":289833,"median_ns":285417,"min_ns":277834,"p25_ns":277834,"p75_ns":'
    '289833,"p90_ns":289833,"ticks_per_pass":1}},"ticks":6,"timed_passes":3,"toke'
    'ns_per_tick":1.6666666666666667,"tpot":{"count":12,"iqr_ns":131812,"max_ns":'
    '422708,"median_ns":183166,"min_ns":166021,"p25_ns":170000,"p75_ns":301812,"p'
    '90_ns":417250},"ttft":{"count":12,"iqr_ns":131833,"max_ns":422708,"median_ns'
    '":289833,"min_ns":277834,"p25_ns":285417,"p75_ns":417250,"p90_ns":421750},"t'
    'tft_mean_ns":351180.6666666667,"wall":{"count":3,"iqr_ns":27000,"max_ns":165'
    '1167,"median_ns":1635584,"min_ns":1624167,"p25_ns":1624167,"p75_ns":1651167,'
    '"p90_ns":1651167},"workload":"multi-turn-chat"},{"admission_prefill_tokens_m'
    'ean":5.25,"batch_size":2,"device":"cpu","e2e":{"count":12,"iqr_ns":387874,"m'
    'ax_ns":893084,"median_ns":779166,"min_ns":450625,"p25_ns":470709,"p75_ns":85'
    '8583,"p90_ns":868792},"hit_rate":0.4166666666666667,"kv":{"computed_bytes":7'
    '168,"device_allocated_bytes":null,"full_recompute_bytes":12288,"reused_bytes'
    '":5120,"tree_final_bytes":10240,"tree_peak_bytes":10240},"mode":"reuse-lpm",'
    '"output_tokens":10,"output_tokens_per_second":6178.083249671789,"output_toke'
    'ns_per_second_range":[5979.967110180894,6230.044389066272],"passes":[{"load_'
    'after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[3.969726562'
    '5,4.99169921875,4.33056640625],"position":5,"repeat":0,"tick_ns":[287084,183'
    '625,422375,436208,167625,175333]},{"load_after":[4.1318359375,5.00830078125,'
    '4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"pos'
    'ition":4,"repeat":1,"tick_ns":[275125,180375,413292,415583,162875,171375]},{'
    '"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.131'
    '8359375,5.00830078125,4.34033203125],"position":3,"repeat":2,"tick_ns":[2752'
    '09,175416,409292,412167,162958,170083]}],"plan":{"computed_prefill_tokens":1'
    '4,"evicted_tokens":0,"final_cached_tokens":20,"hit_tokens":10,"inserted_toke'
    'ns":20,"peak_cached_tokens":20,"prompt_tokens":24,"requests_with_hits":2,"ti'
    'cks":6},"side":"cpu-multi-turn-chat-reuse-lpm-batch-2","slot_kv_bytes":19456'
    ',"tick_kinds":{"decode":{"count":9,"iqr_ns":7791,"max_ns":183625,"median_ns"'
    ':171375,"min_ns":162875,"p25_ns":167625,"p75_ns":175416,"p90_ns":183625,"tic'
    'ks_per_pass":3},"mixed":{"count":6,"iqr_ns":10208,"max_ns":436208,"median_ns'
    '":413292,"min_ns":409292,"p25_ns":412167,"p75_ns":422375,"p90_ns":436208,"ti'
    'cks_per_pass":2},"prefill":{"count":3,"iqr_ns":11959,"max_ns":287084,"median'
    '_ns":275209,"min_ns":275125,"p25_ns":275125,"p75_ns":287084,"p90_ns":287084,'
    '"ticks_per_pass":1}},"ticks":6,"timed_passes":3,"tokens_per_tick":1.66666666'
    '66666667,"tpot":{"count":12,"iqr_ns":131521,"max_ns":436208,"median_ns":1836'
    '25,"min_ns":166520,"p25_ns":171479,"p75_ns":303000,"p90_ns":415583},"ttft":{'
    '"count":12,"iqr_ns":138083,"max_ns":436208,"median_ns":287084,"min_ns":27512'
    '5,"p25_ns":275209,"p75_ns":413292,"p90_ns":422375},"ttft_mean_ns":348646.083'
    '3333333,"wall":{"count":3,"iqr_ns":67125,"max_ns":1672250,"median_ns":161862'
    '5,"min_ns":1605125,"p25_ns":1605125,"p75_ns":1672250,"p90_ns":1672250},"work'
    'load":"multi-turn-chat"},{"admission_prefill_tokens_mean":21.0,"batch_size":'
    '2,"device":"cpu","e2e":{"count":12,"iqr_ns":33918,"max_ns":667916,"median_ns'
    '":482291,"min_ns":470000,"p25_ns":472291,"p75_ns":506209,"p90_ns":639459},"h'
    'it_rate":0.0,"kv":{"computed_bytes":21504,"device_allocated_bytes":null,"ful'
    'l_recompute_bytes":21504,"reused_bytes":0,"tree_final_bytes":0,"tree_peak_by'
    'tes":0},"mode":"no-reuse","output_tokens":9,"output_tokens_per_second":8023.'
    '178069979942,"output_tokens_per_second_range":[7665.2826572979875,8185.53888'
    '1309686],"passes":[{"load_after":[4.1318359375,5.00830078125,4.34033203125],'
    '"load_before":[4.1318359375,5.00830078125,4.34033203125],"position":6,"repea'
    't":0,"tick_ns":[330709,175500,336916,168750,162250]},{"load_after":[4.131835'
    '9375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,'
    '4.34033203125],"position":5,"repeat":1,"tick_ns":[315291,167000,315417,16333'
    '3,160709]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_be'
    'fore":[4.1318359375,5.00830078125,4.34033203125],"position":4,"repeat":2,"ti'
    'ck_ns":[308250,164041,307875,162125,157209]}],"plan":{"computed_prefill_toke'
    'ns":42,"evicted_tokens":0,"final_cached_tokens":0,"hit_tokens":0,"inserted_t'
    'okens":0,"peak_cached_tokens":0,"prompt_tokens":42,"requests_with_hits":0,"t'
    'icks":5},"side":"cpu-few-shot-no-reuse-batch-2","slot_kv_bytes":19456,"tick_'
    'kinds":{"decode":{"count":9,"iqr_ns":4875,"max_ns":175500,"median_ns":163333'
    ',"min_ns":157209,"p25_ns":162125,"p75_ns":167000,"p90_ns":175500,"ticks_per_'
    'pass":3},"prefill":{"count":6,"iqr_ns":22459,"max_ns":336916,"median_ns":315'
    '291,"min_ns":307875,"p25_ns":308250,"p75_ns":330709,"p90_ns":336916,"ticks_p'
    'er_pass":2}},"ticks":5,"timed_passes":3,"tokens_per_tick":1.8,"tpot":{"count'
    '":12,"iqr_ns":4875,"max_ns":175500,"median_ns":164041,"min_ns":159667,"p25_n'
    's":162125,"p75_ns":167000,"p90_ns":175500},"ttft":{"count":12,"iqr_ns":22459'
    ',"max_ns":336916,"median_ns":315291,"min_ns":307875,"p25_ns":308250,"p75_ns"'
    ':330709,"p90_ns":336916},"ttft_mean_ns":319076.3333333333,"wall":{"count":3,'
    '"iqr_ns":74625,"max_ns":1174125,"median_ns":1121750,"min_ns":1099500,"p25_ns'
    '":1099500,"p75_ns":1174125,"p90_ns":1174125},"workload":"few-shot"},{"admiss'
    'ion_prefill_tokens_mean":13.0,"batch_size":2,"device":"cpu","e2e":{"count":1'
    '2,"iqr_ns":35208,"max_ns":690791,"median_ns":512208,"min_ns":483333,"p25_ns"'
    ':500959,"p75_ns":536167,"p90_ns":657791},"hit_rate":0.38095238095238093,"kv"'
    ':{"computed_bytes":13312,"device_allocated_bytes":null,"full_recompute_bytes'
    '":21504,"reused_bytes":8192,"tree_final_bytes":12288,"tree_peak_bytes":12288'
    '},"mode":"reuse-fcfs","output_tokens":9,"output_tokens_per_second":7696.4190'
    '27258151,"output_tokens_per_second_range":[7335.214408317155,7766.9902912621'
    '355],"passes":[{"load_after":[4.1318359375,5.00830078125,4.34033203125],"loa'
    'd_before":[4.1318359375,5.00830078125,4.34033203125],"position":7,"repeat":0'
    ',"tick_ns":[340500,195667,329458,182417,178916]},{"load_after":[4.1318359375'
    ',5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34'
    '033203125],"position":6,"repeat":1,"tick_ns":[325958,186250,302167,181166,17'
    '3834]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before'
    '":[4.1318359375,5.00830078125,4.34033203125],"position":5,"repeat":2,"tick_n'
    's":[317667,183292,307166,178750,171875]}],"plan":{"computed_prefill_tokens":'
    '26,"evicted_tokens":7,"final_cached_tokens":24,"hit_tokens":16,"inserted_tok'
    'ens":31,"peak_cached_tokens":24,"prompt_tokens":42,"requests_with_hits":2,"t'
    'icks":5},"side":"cpu-few-shot-reuse-fcfs-batch-2","slot_kv_bytes":19456,"tic'
    'k_kinds":{"decode":{"count":9,"iqr_ns":4542,"max_ns":195667,"median_ns":1811'
    '66,"min_ns":171875,"p25_ns":178750,"p75_ns":183292,"p90_ns":195667,"ticks_pe'
    'r_pass":3},"prefill":{"count":6,"iqr_ns":22292,"max_ns":340500,"median_ns":3'
    '17667,"min_ns":302167,"p25_ns":307166,"p75_ns":329458,"p90_ns":340500,"ticks'
    '_per_pass":2}},"ticks":5,"timed_passes":3,"tokens_per_tick":1.8,"tpot":{"cou'
    'nt":12,"iqr_ns":7500,"max_ns":195667,"median_ns":182417,"min_ns":175312,"p25'
    '_ns":178750,"p75_ns":186250,"p90_ns":195667},"ttft":{"count":12,"iqr_ns":222'
    '92,"max_ns":340500,"median_ns":317667,"min_ns":302167,"p25_ns":307166,"p75_n'
    's":329458,"p90_ns":340500},"ttft_mean_ns":320486.0,"wall":{"count":3,"iqr_ns'
    '":68208,"max_ns":1226958,"median_ns":1169375,"min_ns":1158750,"p25_ns":11587'
    '50,"p75_ns":1226958,"p90_ns":1226958},"workload":"few-shot"},{"admission_pre'
    'fill_tokens_mean":13.0,"batch_size":2,"device":"cpu","e2e":{"count":12,"iqr_'
    'ns":39750,"max_ns":661167,"median_ns":512458,"min_ns":476000,"p25_ns":481709'
    ',"p75_ns":521459,"p90_ns":658959},"hit_rate":0.38095238095238093,"kv":{"comp'
    'uted_bytes":13312,"device_allocated_bytes":null,"full_recompute_bytes":21504'
    ',"reused_bytes":8192,"tree_final_bytes":12288,"tree_peak_bytes":12288},"mode'
    '":"reuse-lpm","output_tokens":9,"output_tokens_per_second":7668.548301203536'
    ',"output_tokens_per_second_range":[7649.80875478113,7699.434604852184],"pass'
    'es":[{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":'
    '[4.1318359375,5.00830078125,4.34033203125],"position":8,"repeat":0,"tick_ns"'
    ':[330625,190834,297458,182125,175458]},{"load_after":[4.1318359375,5.0083007'
    '8125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125]'
    ',"position":7,"repeat":1,"tick_ns":[325083,187375,300417,181292,179458]},{"l'
    'oad_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.13183'
    '59375,5.00830078125,4.34033203125],"position":6,"repeat":2,"tick_ns":[321292'
    ',188666,297334,178666,182959]}],"plan":{"computed_prefill_tokens":26,"evicte'
    'd_tokens":7,"final_cached_tokens":24,"hit_tokens":16,"inserted_tokens":31,"p'
    'eak_cached_tokens":24,"prompt_tokens":42,"requests_with_hits":2,"ticks":5},"'
    'side":"cpu-few-shot-reuse-lpm-batch-2","slot_kv_bytes":19456,"tick_kinds":{"'
    'decode":{"count":9,"iqr_ns":7917,"max_ns":190834,"median_ns":182125,"min_ns"'
    ':175458,"p25_ns":179458,"p75_ns":187375,"p90_ns":190834,"ticks_per_pass":3},'
    '"prefill":{"count":6,"iqr_ns":27625,"max_ns":330625,"median_ns":300417,"min_'
    'ns":297334,"p25_ns":297458,"p75_ns":325083,"p90_ns":330625,"ticks_per_pass":'
    '2}},"ticks":5,"timed_passes":3,"tokens_per_tick":1.8,"tpot":{"count":12,"iqr'
    '_ns":8291,"max_ns":190834,"median_ns":182125,"min_ns":178666,"p25_ns":180375'
    ',"p75_ns":188666,"p90_ns":190834},"ttft":{"count":12,"iqr_ns":27625,"max_ns"'
    ':330625,"median_ns":300417,"min_ns":297334,"p25_ns":297458,"p75_ns":325083,"'
    'p90_ns":330625},"ttft_mean_ns":312034.8333333333,"wall":{"count":3,"iqr_ns":'
    '7583,"max_ns":1176500,"median_ns":1173625,"min_ns":1168917,"p25_ns":1168917,'
    '"p75_ns":1176500,"p90_ns":1176500},"workload":"few-shot"},{"admission_prefil'
    'l_tokens_mean":11.25,"batch_size":2,"device":"cpu","e2e":{"count":12,"iqr_ns'
    '":411625,"max_ns":966208,"median_ns":554583,"min_ns":452459,"p25_ns":464709,'
    '"p75_ns":876334,"p90_ns":958209},"hit_rate":0.0,"kv":{"computed_bytes":14848'
    ',"device_allocated_bytes":null,"full_recompute_bytes":14848,"reused_bytes":0'
    ',"tree_final_bytes":0,"tree_peak_bytes":0},"mode":"no-reuse","output_tokens"'
    ':10,"output_tokens_per_second":7068.591491253678,"output_tokens_per_second_r'
    'ange":[6988.525539916012,7170.170370418172],"passes":[{"load_after":[4.13183'
    '59375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125'
    ',4.34033203125],"position":9,"repeat":0,"tick_ns":[295959,168750,411625,3877'
    '08,166875]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_b'
    'efore":[4.1318359375,5.00830078125,4.34033203125],"position":8,"repeat":1,"t'
    'ick_ns":[288459,168041,415334,378875,164000]},{"load_after":[4.1318359375,5.'
    '00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033'
    '203125],"position":7,"repeat":2,"tick_ns":[288750,163709,406958,375458,15979'
    '2]}],"plan":{"computed_prefill_tokens":29,"evicted_tokens":0,"final_cached_t'
    'okens":0,"hit_tokens":0,"inserted_tokens":0,"peak_cached_tokens":0,"prompt_t'
    'okens":29,"requests_with_hits":0,"ticks":5},"side":"cpu-control-no-reuse-bat'
    'ch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":6,"iqr_ns":4332,'
    '"max_ns":168750,"median_ns":164000,"min_ns":159792,"p25_ns":163709,"p75_ns":'
    '168041,"p90_ns":168750,"ticks_per_pass":2},"mixed":{"count":6,"iqr_ns":32750'
    ',"max_ns":415334,"median_ns":387708,"min_ns":375458,"p25_ns":378875,"p75_ns"'
    ':411625,"p90_ns":415334,"ticks_per_pass":2},"prefill":{"count":3,"iqr_ns":75'
    '00,"max_ns":295959,"median_ns":288750,"min_ns":288459,"p25_ns":288459,"p75_n'
    's":295959,"p90_ns":295959,"ticks_per_pass":1}},"ticks":5,"timed_passes":3,"t'
    'okens_per_tick":2.0,"tpot":{"count":12,"iqr_ns":113291,"max_ns":291687,"medi'
    'an_ns":168750,"min_ns":159792,"p25_ns":164000,"p75_ns":277291,"p90_ns":29018'
    '7},"ttft":{"count":12,"iqr_ns":98958,"max_ns":415334,"median_ns":295959,"min'
    '_ns":288459,"p25_ns":288750,"p75_ns":387708,"p90_ns":411625},"ttft_mean_ns":'
    '343524.5,"wall":{"count":3,"iqr_ns":36250,"max_ns":1430917,"median_ns":14147'
    '09,"min_ns":1394667,"p25_ns":1394667,"p75_ns":1430917,"p90_ns":1430917},"wor'
    'kload":"control"},{"admission_prefill_tokens_mean":11.25,"batch_size":2,"dev'
    'ice":"cpu","e2e":{"count":12,"iqr_ns":435083,"max_ns":1024542,"median_ns":58'
    '7917,"min_ns":474750,"p25_ns":499084,"p75_ns":934167,"p90_ns":1023500},"hit_'
    'rate":0.0,"kv":{"computed_bytes":14848,"device_allocated_bytes":null,"full_r'
    'ecompute_bytes":14848,"reused_bytes":0,"tree_final_bytes":12288,"tree_peak_b'
    'ytes":12288},"mode":"reuse-fcfs","output_tokens":10,"output_tokens_per_secon'
    'd":6650.222882219898,"output_tokens_per_second_range":[6589.243060703402,667'
    '4.453529117303],"passes":[{"load_after":[4.1318359375,5.00830078125,4.340332'
    '03125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"position":1'
    '0,"repeat":0,"tick_ns":[311459,187625,435083,393583,189875]},{"load_after":['
    '4.1318359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.0083'
    '0078125,4.34033203125],"position":9,"repeat":1,"tick_ns":[301459,177708,4366'
    '25,399792,188125]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],'
    '"load_before":[4.1318359375,5.00830078125,4.34033203125],"position":8,"repea'
    't":2,"tick_ns":[299500,175250,437833,393542,192125]}],"plan":{"computed_pref'
    'ill_tokens":29,"evicted_tokens":13,"final_cached_tokens":24,"hit_tokens":0,"'
    'inserted_tokens":37,"peak_cached_tokens":24,"prompt_tokens":29,"requests_wit'
    'h_hits":0,"ticks":5},"side":"cpu-control-reuse-fcfs-batch-2","slot_kv_bytes"'
    ':19456,"tick_kinds":{"decode":{"count":6,"iqr_ns":12167,"max_ns":192125,"med'
    'ian_ns":187625,"min_ns":175250,"p25_ns":177708,"p75_ns":189875,"p90_ns":1921'
    '25,"ticks_per_pass":2},"mixed":{"count":6,"iqr_ns":43042,"max_ns":437833,"me'
    'dian_ns":399792,"min_ns":393542,"p25_ns":393583,"p75_ns":436625,"p90_ns":437'
    '833,"ticks_per_pass":2},"prefill":{"count":3,"iqr_ns":11959,"max_ns":311459,'
    '"median_ns":301459,"min_ns":299500,"p25_ns":299500,"p75_ns":311459,"p90_ns":'
    '311459,"ticks_per_pass":1}},"ticks":5,"timed_passes":3,"tokens_per_tick":2.0'
    ',"tpot":{"count":12,"iqr_ns":106333,"max_ns":311354,"median_ns":192125,"min_'
    'ns":175250,"p25_ns":187625,"p75_ns":293958,"p90_ns":307166},"ttft":{"count":'
    '12,"iqr_ns":98333,"max_ns":437833,"median_ns":311459,"min_ns":299500,"p25_ns'
    '":301459,"p75_ns":399792,"p90_ns":436625},"ttft_mean_ns":360107.8333333333,"'
    'wall":{"count":3,"iqr_ns":19375,"max_ns":1517625,"median_ns":1503709,"min_ns'
    '":1498250,"p25_ns":1498250,"p75_ns":1517625,"p90_ns":1517625},"workload":"co'
    'ntrol"},{"admission_prefill_tokens_mean":11.25,"batch_size":2,"device":"cpu"'
    ',"e2e":{"count":12,"iqr_ns":431875,"max_ns":1016750,"median_ns":587375,"min_'
    'ns":480375,"p25_ns":489292,"p75_ns":921167,"p90_ns":1013375},"hit_rate":0.0,'
    '"kv":{"computed_bytes":14848,"device_allocated_bytes":null,"full_recompute_b'
    'ytes":14848,"reused_bytes":0,"tree_final_bytes":12288,"tree_peak_bytes":1228'
    '8},"mode":"reuse-lpm","output_tokens":10,"output_tokens_per_second":6679.468'
    '9822159135,"output_tokens_per_second_range":[6654.834371154753,6735.89822866'
    '08425],"passes":[{"load_after":[4.1318359375,5.00830078125,4.34033203125],"l'
    'oad_before":[4.1318359375,5.00830078125,4.34033203125],"position":11,"repeat'
    '":0,"tick_ns":[303667,176708,429375,397000,190375]},{"load_after":[4.1318359'
    '375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4'
    '.34033203125],"position":10,"repeat":1,"tick_ns":[309792,179500,431875,39200'
    '0,189500]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_be'
    'fore":[4.1318359375,5.00830078125,4.34033203125],"position":9,"repeat":2,"ti'
    'ck_ns":[304458,176083,426917,389958,187167]}],"plan":{"computed_prefill_toke'
    'ns":29,"evicted_tokens":13,"final_cached_tokens":24,"hit_tokens":0,"inserted'
    '_tokens":37,"peak_cached_tokens":24,"prompt_tokens":29,"requests_with_hits":'
    '0,"ticks":5},"side":"cpu-control-reuse-lpm-batch-2","slot_kv_bytes":19456,"t'
    'ick_kinds":{"decode":{"count":6,"iqr_ns":12792,"max_ns":190375,"median_ns":1'
    '79500,"min_ns":176083,"p25_ns":176708,"p75_ns":189500,"p90_ns":190375,"ticks'
    '_per_pass":2},"mixed":{"count":6,"iqr_ns":37375,"max_ns":431875,"median_ns":'
    '397000,"min_ns":389958,"p25_ns":392000,"p75_ns":429375,"p90_ns":431875,"tick'
    's_per_pass":2},"prefill":{"count":3,"iqr_ns":6125,"max_ns":309792,"median_ns'
    '":304458,"min_ns":303667,"p25_ns":303667,"p75_ns":309792,"p90_ns":309792,"ti'
    'cks_per_pass":1}},"ticks":5,"timed_passes":3,"tokens_per_tick":2.0,"tpot":{"'
    'count":12,"iqr_ns":114187,"max_ns":305687,"median_ns":190375,"min_ns":176083'
    ',"p25_ns":179500,"p75_ns":293687,"p90_ns":303041},"ttft":{"count":12,"iqr_ns'
    '":92542,"max_ns":431875,"median_ns":309792,"min_ns":303667,"p25_ns":304458,"'
    'p75_ns":397000,"p90_ns":429375},"ttft_mean_ns":358579.9166666667,"wall":{"co'
    'unt":3,"iqr_ns":18084,"max_ns":1502667,"median_ns":1497125,"min_ns":1484583,'
    '"p25_ns":1484583,"p75_ns":1502667,"p90_ns":1502667},"workload":"control"},{"'
    'admission_prefill_tokens_mean":23.0,"batch_size":2,"device":"mps","e2e":{"co'
    'unt":12,"iqr_ns":7131791,"max_ns":17104167,"median_ns":9890167,"min_ns":7369'
    '792,"p25_ns":8544750,"p75_ns":15676541,"p90_ns":15927542},"hit_rate":0.0,"kv'
    '":{"computed_bytes":31232,"device_allocated_bytes":{"end":113920,"peak":1139'
    '20,"start":113408},"full_recompute_bytes":31232,"reused_bytes":0,"tree_final'
    '_bytes":0,"tree_peak_bytes":0},"mode":"no-reuse","output_tokens":9,"output_t'
    'okens_per_second":368.7825565850735,"output_tokens_per_second_range":[333.40'
    '3298632965,371.0925806718161],"passes":[{"load_after":[4.1318359375,5.008300'
    '78125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125'
    '],"position":12,"repeat":0,"tick_ns":[7405542,1884833,7813792,7624833,226533'
    '4]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":['
    '4.1318359375,5.00830078125,4.34033203125],"position":11,"repeat":1,"tick_ns"'
    ':[6351541,2193209,7131791,6814792,1761375]},{"load_after":[4.1318359375,5.00'
    '830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.3403320'
    '3125],"position":10,"repeat":2,"tick_ns":[5841667,1528125,8557750,7125041,13'
    '52042]}],"plan":{"computed_prefill_tokens":61,"evicted_tokens":0,"final_cach'
    'ed_tokens":0,"hit_tokens":0,"inserted_tokens":0,"peak_cached_tokens":0,"prom'
    'pt_tokens":61,"requests_with_hits":0,"ticks":5},"side":"mps-shared-system-pr'
    'ompt-no-reuse-batch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count"'
    ':6,"iqr_ns":665084,"max_ns":2265334,"median_ns":1761375,"min_ns":1352042,"p2'
    '5_ns":1528125,"p75_ns":2193209,"p90_ns":2265334,"ticks_per_pass":2},"mixed":'
    '{"count":6,"iqr_ns":688751,"max_ns":8557750,"median_ns":7131791,"min_ns":681'
    '4792,"p25_ns":7125041,"p75_ns":7813792,"p90_ns":8557750,"ticks_per_pass":2},'
    '"prefill":{"count":3,"iqr_ns":1563875,"max_ns":7405542,"median_ns":6351541,"'
    'min_ns":5841667,"p25_ns":5841667,"p75_ns":7405542,"p90_ns":7405542,"ticks_pe'
    'r_pass":1}},"ticks":5,"timed_passes":3,"tokens_per_tick":1.8,"tpot":{"count"'
    ':12,"iqr_ns":3281562,"max_ns":7624833,"median_ns":2265334,"min_ns":1352042,"'
    'p25_ns":1761375,"p75_ns":5042937,"p90_ns":7125041},"ttft":{"count":12,"iqr_n'
    's":1054001,"max_ns":8557750,"median_ns":7125041,"min_ns":5841667,"p25_ns":63'
    '51541,"p75_ns":7405542,"p90_ns":7813792},"ttft_mean_ns":7022124.916666667,"w'
    'all":{"count":3,"iqr_ns":2741626,"max_ns":26994334,"median_ns":24404625,"min'
    '_ns":24252708,"p25_ns":24252708,"p75_ns":26994334,"p90_ns":26994334},"worklo'
    'ad":"shared-system-prompt"},{"admission_prefill_tokens_mean":17.0,"batch_siz'
    'e":2,"device":"mps","e2e":{"count":12,"iqr_ns":7170917,"max_ns":14023833,"me'
    'dian_ns":9409958,"min_ns":3129125,"p25_ns":4991750,"p75_ns":12162667,"p90_ns'
    '":13035833},"hit_rate":0.39344262295081966,"kv":{"computed_bytes":18944,"dev'
    'ice_allocated_bytes":{"end":126208,"peak":126208,"start":113408},"full_recom'
    'pute_bytes":31232,"reused_bytes":12288,"tree_final_bytes":12288,"tree_peak_b'
    'ytes":12288},"mode":"reuse-fcfs","output_tokens":9,"output_tokens_per_second'
    '":460.61527043004014,"output_tokens_per_second_range":[440.4217517843687,460'
    '.76265537108725],"passes":[{"load_after":[4.1318359375,5.00830078125,4.34033'
    '203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"position":'
    '13,"repeat":0,"tick_ns":[2664708,2327042,7391083,5644750,1505250]},{"load_af'
    'ter":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,'
    '5.00830078125,4.34033203125],"position":12,"repeat":1,"tick_ns":[2801583,162'
    '1542,6664833,7359000,1988000]},{"load_after":[4.1318359375,5.00830078125,4.3'
    '4033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"positi'
    'on":11,"repeat":2,"tick_ns":[1739208,1389917,6280833,5881834,4247291]}],"pla'
    'n":{"computed_prefill_tokens":37,"evicted_tokens":6,"final_cached_tokens":24'
    ',"hit_tokens":24,"inserted_tokens":30,"peak_cached_tokens":24,"prompt_tokens'
    '":61,"requests_with_hits":2,"ticks":5},"side":"mps-shared-system-prompt-reus'
    'e-fcfs-batch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":6,"iqr'
    '_ns":821792,"max_ns":4247291,"median_ns":1621542,"min_ns":1389917,"p25_ns":1'
    '505250,"p75_ns":2327042,"p90_ns":4247291,"ticks_per_pass":2},"mixed":{"count'
    '":6,"iqr_ns":1477166,"max_ns":7391083,"median_ns":6280833,"min_ns":5644750,"'
    'p25_ns":5881834,"p75_ns":7359000,"p90_ns":7391083,"ticks_per_pass":2},"prefi'
    'll":{"count":3,"iqr_ns":1062375,"max_ns":2801583,"median_ns":2664708,"min_ns'
    '":1739208,"p25_ns":1739208,"p75_ns":2801583,"p90_ns":2801583,"ticks_per_pass'
    '":1}},"ticks":5,"timed_passes":3,"tokens_per_tick":1.8,"tpot":{"count":12,"i'
    'qr_ns":3237520,"max_ns":7359000,"median_ns":3835375,"min_ns":1389917,"p25_ns'
    '":1621542,"p75_ns":4859062,"p90_ns":5881834},"ttft":{"count":12,"iqr_ns":361'
    '6125,"max_ns":7391083,"median_ns":2801583,"min_ns":1739208,"p25_ns":2664708,'
    '"p75_ns":6280833,"p90_ns":7359000},"ttft_mean_ns":4469444.25,"wall":{"count"'
    ':3,"iqr_ns":902125,"max_ns":20434958,"median_ns":19539083,"min_ns":19532833,'
    '"p25_ns":19532833,"p75_ns":20434958,"p90_ns":20434958},"workload":"shared-sy'
    'stem-prompt"},{"admission_prefill_tokens_mean":17.0,"batch_size":2,"device":'
    '"mps","e2e":{"count":12,"iqr_ns":2289458,"max_ns":8683208,"median_ns":552245'
    '9,"min_ns":3283791,"p25_ns":4125500,"p75_ns":6414958,"p90_ns":8339542},"hit_'
    'rate":0.39344262295081966,"kv":{"computed_bytes":18944,"device_allocated_byt'
    'es":{"end":126208,"peak":126208,"start":113408},"full_recompute_bytes":31232'
    ',"reused_bytes":12288,"tree_final_bytes":12288,"tree_peak_bytes":12288},"mod'
    'e":"reuse-lpm","output_tokens":9,"output_tokens_per_second":813.917997761725'
    '5,"output_tokens_per_second_range":[619.9574640295513,853.8528401707023],"pa'
    'sses":[{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before'
    '":[4.1318359375,5.00830078125,4.34033203125],"position":14,"repeat":0,"tick_'
    'ns":[1808083,1475708,3511584,2853000,1409250]},{"load_after":[4.1318359375,5'
    '.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.3403'
    '3203125],"position":13,"repeat":1,"tick_ns":[2369667,2051958,4261583,4077959'
    ',1755958]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_be'
    'fore":[4.1318359375,5.00830078125,4.34033203125],"position":12,"repeat":2,"t'
    'ick_ns":[2166833,1459958,2788167,2734292,1391208]}],"plan":{"computed_prefil'
    'l_tokens":37,"evicted_tokens":6,"final_cached_tokens":24,"hit_tokens":24,"in'
    'serted_tokens":30,"peak_cached_tokens":24,"prompt_tokens":61,"requests_with_'
    'hits":2,"ticks":5},"side":"mps-shared-system-prompt-reuse-lpm-batch-2","slot'
    '_kv_bytes":19456,"tick_kinds":{"decode":{"count":6,"iqr_ns":346708,"max_ns":'
    '2051958,"median_ns":1459958,"min_ns":1391208,"p25_ns":1409250,"p75_ns":17559'
    '58,"p90_ns":2051958,"ticks_per_pass":2},"mixed":{"count":6,"iqr_ns":1289792,'
    '"max_ns":4261583,"median_ns":2853000,"min_ns":2734292,"p25_ns":2788167,"p75_'
    'ns":4077959,"p90_ns":4261583,"ticks_per_pass":2},"prefill":{"count":3,"iqr_n'
    's":561584,"max_ns":2369667,"median_ns":2166833,"min_ns":1808083,"p25_ns":180'
    '8083,"p75_ns":2369667,"p90_ns":2369667,"ticks_per_pass":1}},"ticks":5,"timed'
    '_passes":3,"tokens_per_tick":1.8,"tpot":{"count":12,"iqr_ns":1274334,"max_ns'
    '":4077959,"median_ns":2051958,"min_ns":1391208,"p25_ns":1459958,"p75_ns":273'
    '4292,"p90_ns":3156770},"ttft":{"count":12,"iqr_ns":686167,"max_ns":4261583,"'
    'median_ns":2369667,"min_ns":1808083,"p25_ns":2166833,"p75_ns":2853000,"p90_n'
    's":4077959},"ttft_mean_ns":2742979.25,"wall":{"count":3,"iqr_ns":3976667,"ma'
    'x_ns":14517125,"median_ns":11057625,"min_ns":10540458,"p25_ns":10540458,"p75'
    '_ns":14517125,"p90_ns":14517125},"workload":"shared-system-prompt"},{"admiss'
    'ion_prefill_tokens_mean":7.75,"batch_size":2,"device":"mps","e2e":{"count":1'
    '2,"iqr_ns":4633292,"max_ns":22262208,"median_ns":11403750,"min_ns":6362458,"'
    'p25_ns":8190375,"p75_ns":12823667,"p90_ns":17236250},"hit_rate":0.0,"kv":{"c'
    'omputed_bytes":12288,"device_allocated_bytes":{"end":113920,"peak":113920,"s'
    'tart":113408},"full_recompute_bytes":12288,"reused_bytes":0,"tree_final_byte'
    's":0,"tree_peak_bytes":0},"mode":"no-reuse","output_tokens":10,"output_token'
    's_per_second":444.6132393907056,"output_tokens_per_second_range":[297.035955'
    '43011136,489.27769939277215],"passes":[{"load_after":[4.1318359375,5.0083007'
    '8125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125]'
    ',"position":15,"repeat":0,"tick_ns":[5350041,1400917,5539333,7613125,1273250'
    ',1314792]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_be'
    'fore":[4.1318359375,5.00830078125,4.34033203125],"position":14,"repeat":1,"t'
    'ick_ns":[6397792,6425875,9438541,7797709,1719583,1886458]},{"load_after":[4.'
    '1318359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.008300'
    '78125,4.34033203125],"position":13,"repeat":2,"tick_ns":[4891333,1471125,588'
    '5458,5471834,1377208,1341333]}],"plan":{"computed_prefill_tokens":24,"evicte'
    'd_tokens":0,"final_cached_tokens":0,"hit_tokens":0,"inserted_tokens":0,"peak'
    '_cached_tokens":0,"prompt_tokens":24,"requests_with_hits":0,"ticks":6},"side'
    '":"mps-multi-turn-chat-no-reuse-batch-2","slot_kv_bytes":19456,"tick_kinds":'
    '{"decode":{"count":9,"iqr_ns":378250,"max_ns":6425875,"median_ns":1400917,"m'
    'in_ns":1273250,"p25_ns":1341333,"p75_ns":1719583,"p90_ns":6425875,"ticks_per'
    '_pass":3},"mixed":{"count":6,"iqr_ns":2258376,"max_ns":9438541,"median_ns":5'
    '885458,"min_ns":5471834,"p25_ns":5539333,"p75_ns":7797709,"p90_ns":9438541,"'
    'ticks_per_pass":2},"prefill":{"count":3,"iqr_ns":1506459,"max_ns":6397792,"m'
    'edian_ns":5350041,"min_ns":4891333,"p25_ns":4891333,"p75_ns":6397792,"p90_ns'
    '":6397792,"ticks_per_pass":1}},"ticks":6,"timed_passes":3,"tokens_per_tick":'
    '1.6666666666666667,"tpot":{"count":12,"iqr_ns":5024958,"max_ns":7932208,"med'
    'ian_ns":3470125,"min_ns":1294021,"p25_ns":1400917,"p75_ns":6425875,"p90_ns":'
    '7797709},"ttft":{"count":12,"iqr_ns":1047751,"max_ns":9438541,"median_ns":55'
    '39333,"min_ns":4891333,"p25_ns":5350041,"p75_ns":6397792,"p90_ns":7797709},"'
    'ttft_mean_ns":6252027.666666667,"wall":{"count":3,"iqr_ns":13227667,"max_ns"'
    ':33665958,"median_ns":22491458,"min_ns":20438291,"p25_ns":20438291,"p75_ns":'
    '33665958,"p90_ns":33665958},"workload":"multi-turn-chat"},{"admission_prefil'
    'l_tokens_mean":5.25,"batch_size":2,"device":"mps","e2e":{"count":12,"iqr_ns"'
    ':7490624,"max_ns":16257000,"median_ns":9024166,"min_ns":2886708,"p25_ns":460'
    '6167,"p75_ns":12096791,"p90_ns":12652625},"hit_rate":0.4166666666666667,"kv"'
    ':{"computed_bytes":7168,"device_allocated_bytes":{"end":124160,"peak":124160'
    ',"start":113408},"full_recompute_bytes":12288,"reused_bytes":5120,"tree_fina'
    'l_bytes":10240,"tree_peak_bytes":10240},"mode":"reuse-fcfs","output_tokens":'
    '10,"output_tokens_per_second":546.6049003129312,"output_tokens_per_second_ra'
    'nge":[410.050333678459,569.3450613102076],"passes":[{"load_after":[4.1318359'
    '375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4'
    '.34033203125],"position":16,"repeat":0,"tick_ns":[1558458,1328250,6137458,65'
    '15167,1447417,1308000]},{"load_after":[4.1318359375,5.00830078125,4.34033203'
    '125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"position":15,'
    '"repeat":1,"tick_ns":[2904292,1701875,7684292,8572708,1858542,1665541]},{"lo'
    'ad_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.131835'
    '9375,5.00830078125,4.34033203125],"position":14,"repeat":2,"tick_ns":[162654'
    '1,1578917,5743583,5908917,1358917,1347166]}],"plan":{"computed_prefill_token'
    's":14,"evicted_tokens":0,"final_cached_tokens":20,"hit_tokens":10,"inserted_'
    'tokens":20,"peak_cached_tokens":20,"prompt_tokens":24,"requests_with_hits":2'
    ',"ticks":6},"side":"mps-multi-turn-chat-reuse-fcfs-batch-2","slot_kv_bytes":'
    '19456,"tick_kinds":{"decode":{"count":9,"iqr_ns":318375,"max_ns":1858542,"me'
    'dian_ns":1447417,"min_ns":1308000,"p25_ns":1347166,"p75_ns":1665541,"p90_ns"'
    ':1858542,"ticks_per_pass":3},"mixed":{"count":6,"iqr_ns":1775375,"max_ns":85'
    '72708,"median_ns":6137458,"min_ns":5743583,"p25_ns":5908917,"p75_ns":7684292'
    ',"p90_ns":8572708,"ticks_per_pass":2},"prefill":{"count":3,"iqr_ns":1345834,'
    '"max_ns":2904292,"median_ns":1626541,"min_ns":1558458,"p25_ns":1558458,"p75_'
    'ns":2904292,"p90_ns":2904292,"ticks_per_pass":1}},"ticks":6,"timed_passes":3'
    ',"tokens_per_tick":1.6666666666666667,"tpot":{"count":12,"iqr_ns":3315375,"m'
    'ax_ns":8572708,"median_ns":1762041,"min_ns":1328250,"p25_ns":1377708,"p75_ns'
    '":4693083,"p90_ns":6515167},"ttft":{"count":12,"iqr_ns":4510917,"max_ns":857'
    '2708,"median_ns":2904292,"min_ns":1558458,"p25_ns":1626541,"p75_ns":6137458,'
    '"p90_ns":7684292},"ttft_mean_ns":4395058.916666667,"wall":{"count":3,"iqr_ns'
    '":6823209,"max_ns":24387250,"median_ns":18294750,"min_ns":17564041,"p25_ns":'
    '17564041,"p75_ns":24387250,"p90_ns":24387250},"workload":"multi-turn-chat"},'
    '{"admission_prefill_tokens_mean":5.25,"batch_size":2,"device":"mps","e2e":{"'
    'count":12,"iqr_ns":2644041,"max_ns":7570625,"median_ns":5924750,"min_ns":300'
    '7375,"p25_ns":3613875,"p75_ns":6257916,"p90_ns":7243167},"hit_rate":0.416666'
    '6666666667,"kv":{"computed_bytes":7168,"device_allocated_bytes":{"end":12416'
    '0,"peak":124160,"start":113408},"full_recompute_bytes":12288,"reused_bytes":'
    '5120,"tree_final_bytes":10240,"tree_peak_bytes":10240},"mode":"reuse-lpm","o'
    'utput_tokens":10,"output_tokens_per_second":822.5121577578319,"output_tokens'
    '_per_second_range":[706.356010351506,861.3573803641353],"passes":[{"load_aft'
    'er":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5'
    '.00830078125,4.34033203125],"position":17,"repeat":0,"tick_ns":[1667500,1339'
    '875,3225750,3032166,1413000,1479584]},{"load_after":[4.1318359375,5.00830078'
    '125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],'
    '"position":16,"repeat":1,"tick_ns":[2038667,1575208,3956750,3286417,1697417,'
    '1602708]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_bef'
    'ore":[4.1318359375,5.00830078125,4.34033203125],"position":15,"repeat":2,"ti'
    'ck_ns":[1628375,1800625,2739916,2766584,1320791,1353292]}],"plan":{"computed'
    '_prefill_tokens":14,"evicted_tokens":0,"final_cached_tokens":20,"hit_tokens"'
    ':10,"inserted_tokens":20,"peak_cached_tokens":20,"prompt_tokens":24,"request'
    's_with_hits":2,"ticks":6},"side":"mps-multi-turn-chat-reuse-lpm-batch-2","sl'
    'ot_kv_bytes":19456,"tick_kinds":{"decode":{"count":9,"iqr_ns":249416,"max_ns'
    '":1800625,"median_ns":1479584,"min_ns":1320791,"p25_ns":1353292,"p75_ns":160'
    '2708,"p90_ns":1800625,"ticks_per_pass":3},"mixed":{"count":6,"iqr_ns":519833'
    ',"max_ns":3956750,"median_ns":3032166,"min_ns":2739916,"p25_ns":2766584,"p75'
    '_ns":3286417,"p90_ns":3956750,"ticks_per_pass":2},"prefill":{"count":3,"iqr_'
    'ns":410292,"max_ns":2038667,"median_ns":1667500,"min_ns":1628375,"p25_ns":16'
    '28375,"p75_ns":2038667,"p90_ns":2038667,"ticks_per_pass":1}},"ticks":6,"time'
    'd_passes":3,"tokens_per_tick":1.6666666666666667,"tpot":{"count":12,"iqr_ns"'
    ':1319687,"max_ns":3286417,"median_ns":1800625,"min_ns":1337041,"p25_ns":1446'
    '292,"p75_ns":2765979,"p90_ns":3032166},"ttft":{"count":12,"iqr_ns":1364666,"'
    'max_ns":3956750,"median_ns":2038667,"min_ns":1628375,"p25_ns":1667500,"p75_n'
    's":3032166,"p90_ns":3286417},"ttft_mean_ns":2473055.5833333335,"wall":{"coun'
    't":3,"iqr_ns":2547584,"max_ns":14157167,"median_ns":12157875,"min_ns":116095'
    '83,"p25_ns":11609583,"p75_ns":14157167,"p90_ns":14157167},"workload":"multi-'
    'turn-chat"},{"admission_prefill_tokens_mean":21.0,"batch_size":2,"device":"m'
    'ps","e2e":{"count":12,"iqr_ns":1564916,"max_ns":10224250,"median_ns":7415375'
    ',"min_ns":6232875,"p25_ns":7302792,"p75_ns":8867708,"p90_ns":8939417},"hit_r'
    'ate":0.0,"kv":{"computed_bytes":21504,"device_allocated_bytes":{"end":113920'
    ',"peak":113920,"start":113408},"full_recompute_bytes":21504,"reused_bytes":0'
    ',"tree_final_bytes":0,"tree_peak_bytes":0},"mode":"no-reuse","output_tokens"'
    ':9,"output_tokens_per_second":546.8755933979963,"output_tokens_per_second_ra'
    'nge":[538.1031755441434,550.3900094183962],"passes":[{"load_after":[4.131835'
    '9375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,'
    '4.34033203125],"position":18,"repeat":0,"tick_ns":[6130750,1655250,5366125,1'
    '936667,1636625]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"l'
    'oad_before":[4.1318359375,5.00830078125,4.34033203125],"position":17,"repeat'
    '":1,"tick_ns":[5785791,1629584,5604708,1705458,1626500]},{"load_after":[4.13'
    '18359375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078'
    '125,4.34033203125],"position":16,"repeat":2,"tick_ns":[4889458,1343417,45494'
    '17,4318291,1356542]}],"plan":{"computed_prefill_tokens":42,"evicted_tokens":'
    '0,"final_cached_tokens":0,"hit_tokens":0,"inserted_tokens":0,"peak_cached_to'
    'kens":0,"prompt_tokens":42,"requests_with_hits":0,"ticks":5},"side":"mps-few'
    '-shot-no-reuse-batch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count'
    '":9,"iqr_ns":78958,"max_ns":4318291,"median_ns":1636625,"min_ns":1343417,"p2'
    '5_ns":1626500,"p75_ns":1705458,"p90_ns":4318291,"ticks_per_pass":3},"prefill'
    '":{"count":6,"iqr_ns":896333,"max_ns":6130750,"median_ns":5366125,"min_ns":4'
    '549417,"p25_ns":4889458,"p75_ns":5785791,"p90_ns":6130750,"ticks_per_pass":2'
    '}},"ticks":5,"timed_passes":3,"tokens_per_tick":1.8,"tpot":{"count":12,"iqr_'
    'ns":157062,"max_ns":4318291,"median_ns":1655250,"min_ns":1343417,"p25_ns":16'
    '29584,"p75_ns":1786646,"p90_ns":2837416},"ttft":{"count":12,"iqr_ns":896333,'
    '"max_ns":6130750,"median_ns":5366125,"min_ns":4549417,"p25_ns":4889458,"p75_'
    'ns":5785791,"p90_ns":6130750},"ttft_mean_ns":5387708.166666667,"wall":{"coun'
    't":3,"iqr_ns":373376,"max_ns":16725417,"median_ns":16457125,"min_ns":1635204'
    '1,"p25_ns":16352041,"p75_ns":16725417,"p90_ns":16725417},"workload":"few-sho'
    't"},{"admission_prefill_tokens_mean":13.0,"batch_size":2,"device":"mps","e2e'
    '":{"count":12,"iqr_ns":4386459,"max_ns":12720917,"median_ns":3818375,"min_ns'
    '":3039708,"p25_ns":3651958,"p75_ns":8038417,"p90_ns":11096250},"hit_rate":0.'
    '38095238095238093,"kv":{"computed_bytes":13312,"device_allocated_bytes":{"en'
    'd":126208,"peak":126208,"start":113408},"full_recompute_bytes":21504,"reused'
    '_bytes":8192,"tree_final_bytes":12288,"tree_peak_bytes":12288},"mode":"reuse'
    '-fcfs","output_tokens":9,"output_tokens_per_second":664.3312715935343,"outpu'
    't_tokens_per_second_range":[549.6896543826298,832.7068756144105],"passes":[{'
    '"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.131'
    '8359375,5.00830078125,4.34033203125],"position":19,"repeat":0,"tick_ns":[206'
    '9083,1749292,6300458,1737959,1690666]},{"load_after":[4.1318359375,5.0083007'
    '8125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125]'
    ',"position":18,"repeat":1,"tick_ns":[2047417,1604541,6245917,4850333,1624667'
    ']},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4'
    '.1318359375,5.00830078125,4.34033203125],"position":17,"repeat":2,"tick_ns":'
    '[1635250,1404458,4771042,1573083,1424292]}],"plan":{"computed_prefill_tokens'
    '":26,"evicted_tokens":7,"final_cached_tokens":24,"hit_tokens":16,"inserted_t'
    'okens":31,"peak_cached_tokens":24,"prompt_tokens":42,"requests_with_hits":2,'
    '"ticks":5},"side":"mps-few-shot-reuse-fcfs-batch-2","slot_kv_bytes":19456,"t'
    'ick_kinds":{"decode":{"count":9,"iqr_ns":164876,"max_ns":4850333,"median_ns"'
    ':1624667,"min_ns":1404458,"p25_ns":1573083,"p75_ns":1737959,"p90_ns":4850333'
    ',"ticks_per_pass":3},"prefill":{"count":6,"iqr_ns":4198500,"max_ns":6300458,'
    '"median_ns":2069083,"min_ns":1635250,"p25_ns":2047417,"p75_ns":6245917,"p90_'
    'ns":6300458,"ticks_per_pass":2}},"ticks":5,"timed_passes":3,"tokens_per_tick'
    '":1.8,"tpot":{"count":12,"iqr_ns":250605,"max_ns":4850333,"median_ns":160454'
    '1,"min_ns":1404458,"p25_ns":1498687,"p75_ns":1749292,"p90_ns":3237500},"ttft'
    '":{"count":12,"iqr_ns":4198500,"max_ns":6300458,"median_ns":2069083,"min_ns"'
    ':1635250,"p25_ns":2047417,"p75_ns":6245917,"p90_ns":6300458},"ttft_mean_ns":'
    '3844861.1666666665,"wall":{"count":3,"iqr_ns":5564750,"max_ns":16372875,"med'
    'ian_ns":13547458,"min_ns":10808125,"p25_ns":10808125,"p75_ns":16372875,"p90_'
    'ns":16372875},"workload":"few-shot"},{"admission_prefill_tokens_mean":13.0,"'
    'batch_size":2,"device":"mps","e2e":{"count":12,"iqr_ns":1130208,"max_ns":661'
    '3916,"median_ns":3766792,"min_ns":2998500,"p25_ns":3073583,"p75_ns":4203791,'
    '"p90_ns":5372500},"hit_rate":0.38095238095238093,"kv":{"computed_bytes":1331'
    '2,"device_allocated_bytes":{"end":126208,"peak":126208,"start":113408},"full'
    '_recompute_bytes":21504,"reused_bytes":8192,"tree_final_bytes":12288,"tree_p'
    'eak_bytes":12288},"mode":"reuse-lpm","output_tokens":9,"output_tokens_per_se'
    'cond":941.6524913090707,"output_tokens_per_second_range":[896.0648416414474,'
    '1211.2240091514702],"passes":[{"load_after":[4.1318359375,5.00830078125,4.34'
    '033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"positio'
    'n":20,"repeat":0,"tick_ns":[2543666,1641500,2094667,1672125,1605708]},{"load'
    '_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.13183593'
    '75,5.00830078125,4.34033203125],"position":19,"repeat":1,"tick_ns":[1879333,'
    '1550667,2431500,1772291,2410125]},{"load_after":[4.1318359375,5.00830078125,'
    '4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"pos'
    'ition":18,"repeat":2,"tick_ns":[1669208,1404375,1624084,1374416,1358417]}],"'
    'plan":{"computed_prefill_tokens":26,"evicted_tokens":7,"final_cached_tokens"'
    ':24,"hit_tokens":16,"inserted_tokens":31,"peak_cached_tokens":24,"prompt_tok'
    'ens":42,"requests_with_hits":2,"ticks":5},"side":"mps-few-shot-reuse-lpm-bat'
    'ch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":9,"iqr_ns":26775'
    '0,"max_ns":2410125,"median_ns":1605708,"min_ns":1358417,"p25_ns":1404375,"p7'
    '5_ns":1672125,"p90_ns":2410125,"ticks_per_pass":3},"prefill":{"count":6,"iqr'
    '_ns":762292,"max_ns":2543666,"median_ns":1879333,"min_ns":1624084,"p25_ns":1'
    '669208,"p75_ns":2431500,"p90_ns":2543666,"ticks_per_pass":2}},"ticks":5,"tim'
    'ed_passes":3,"tokens_per_tick":1.8,"tpot":{"count":12,"iqr_ns":237125,"max_n'
    's":2091208,"median_ns":1550667,"min_ns":1366416,"p25_ns":1404375,"p75_ns":16'
    '41500,"p90_ns":1772291},"ttft":{"count":12,"iqr_ns":762292,"max_ns":2543666,'
    '"median_ns":1879333,"min_ns":1624084,"p25_ns":1669208,"p75_ns":2431500,"p90_'
    'ns":2543666},"ttft_mean_ns":2040409.6666666667,"wall":{"count":3,"iqr_ns":26'
    '13416,"max_ns":10043916,"median_ns":9557666,"min_ns":7430500,"p25_ns":743050'
    '0,"p75_ns":10043916,"p90_ns":10043916},"workload":"few-shot"},{"admission_pr'
    'efill_tokens_mean":11.25,"batch_size":2,"device":"mps","e2e":{"count":12,"iq'
    'r_ns":7237666,"max_ns":18944916,"median_ns":11707250,"min_ns":5623583,"p25_n'
    's":6125334,"p75_ns":13363000,"p90_ns":13972333},"hit_rate":0.0,"kv":{"comput'
    'ed_bytes":14848,"device_allocated_bytes":{"end":113920,"peak":113920,"start"'
    ':113408},"full_recompute_bytes":14848,"reused_bytes":0,"tree_final_bytes":0,'
    '"tree_peak_bytes":0},"mode":"no-reuse","output_tokens":10,"output_tokens_per'
    '_second":510.3104136596626,"output_tokens_per_second_range":[398.87914958965'
    '31,519.2209090260064],"passes":[{"load_after":[4.1318359375,5.00830078125,4.'
    '34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"posit'
    'ion":21,"repeat":0,"tick_ns":[4500375,1624959,7237666,9917292,1789958]},{"lo'
    'ad_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":[4.131835'
    '9375,5.00830078125,4.34033203125],"position":20,"repeat":1,"tick_ns":[421150'
    '0,1412083,6278750,5720292,1973291]},{"load_after":[4.1318359375,5.0083007812'
    '5,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125],"p'
    'osition":19,"repeat":2,"tick_ns":[4235500,1453709,6387250,5766625,1416541]}]'
    ',"plan":{"computed_prefill_tokens":29,"evicted_tokens":0,"final_cached_token'
    's":0,"hit_tokens":0,"inserted_tokens":0,"peak_cached_tokens":0,"prompt_token'
    's":29,"requests_with_hits":0,"ticks":5},"side":"mps-control-no-reuse-batch-2'
    '","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":6,"iqr_ns":373417,"m'
    'ax_ns":1973291,"median_ns":1453709,"min_ns":1412083,"p25_ns":1416541,"p75_ns'
    '":1789958,"p90_ns":1973291,"ticks_per_pass":2},"mixed":{"count":6,"iqr_ns":1'
    '471041,"max_ns":9917292,"median_ns":6278750,"min_ns":5720292,"p25_ns":576662'
    '5,"p75_ns":7237666,"p90_ns":9917292,"ticks_per_pass":2},"prefill":{"count":3'
    ',"iqr_ns":288875,"max_ns":4500375,"median_ns":4235500,"min_ns":4211500,"p25_'
    'ns":4211500,"p75_ns":4500375,"p90_ns":4500375,"ticks_per_pass":1}},"ticks":5'
    ',"timed_passes":3,"tokens_per_tick":2.0,"tpot":{"count":12,"iqr_ns":2393082,'
    '"max_ns":5853625,"median_ns":1973291,"min_ns":1412083,"p25_ns":1453709,"p75_'
    'ns":3846791,"p90_ns":4431312},"ttft":{"count":12,"iqr_ns":2043250,"max_ns":9'
    '917292,"median_ns":4500375,"min_ns":4211500,"p25_ns":4235500,"p75_ns":627875'
    '0,"p90_ns":7237666},"ttft_mean_ns":5600218.75,"wall":{"count":3,"iqr_ns":581'
    '0625,"max_ns":25070250,"median_ns":19595916,"min_ns":19259625,"p25_ns":19259'
    '625,"p75_ns":25070250,"p90_ns":25070250},"workload":"control"},{"admission_p'
    'refill_tokens_mean":11.25,"batch_size":2,"device":"mps","e2e":{"count":12,"i'
    'qr_ns":3231458,"max_ns":8215417,"median_ns":4931458,"min_ns":3153667,"p25_ns'
    '":3597375,"p75_ns":6828833,"p90_ns":6893958},"hit_rate":0.0,"kv":{"computed_'
    'bytes":14848,"device_allocated_bytes":{"end":126208,"peak":126208,"start":11'
    '3408},"full_recompute_bytes":14848,"reused_bytes":0,"tree_final_bytes":12288'
    ',"tree_peak_bytes":12288},"mode":"reuse-fcfs","output_tokens":10,"output_tok'
    'ens_per_second":959.0907512768855,"output_tokens_per_second_range":[846.5399'
    '204523368,1001.7530678687704],"passes":[{"load_after":[4.1318359375,5.008300'
    '78125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.34033203125'
    '],"position":22,"repeat":0,"tick_ns":[2020209,1577166,3283959,3265833,166562'
    '5]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_before":['
    '4.1318359375,5.00830078125,4.34033203125],"position":21,"repeat":1,"tick_ns"'
    ':[1685500,1468167,2737625,2682625,1408583]},{"load_after":[4.1318359375,5.00'
    '830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.3403320'
    '3125],"position":20,"repeat":2,"tick_ns":[1587917,1944667,2859083,2643208,13'
    '91667]}],"plan":{"computed_prefill_tokens":29,"evicted_tokens":13,"final_cac'
    'hed_tokens":24,"hit_tokens":0,"inserted_tokens":37,"peak_cached_tokens":24,"'
    'prompt_tokens":29,"requests_with_hits":0,"ticks":5},"side":"mps-control-reus'
    'e-fcfs-batch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count":6,"iqr'
    '_ns":257042,"max_ns":1944667,"median_ns":1468167,"min_ns":1391667,"p25_ns":1'
    '408583,"p75_ns":1665625,"p90_ns":1944667,"ticks_per_pass":2},"mixed":{"count'
    '":6,"iqr_ns":583208,"max_ns":3283959,"median_ns":2737625,"min_ns":2643208,"p'
    '25_ns":2682625,"p75_ns":3265833,"p90_ns":3283959,"ticks_per_pass":2},"prefil'
    'l":{"count":3,"iqr_ns":432292,"max_ns":2020209,"median_ns":1685500,"min_ns":'
    '1587917,"p25_ns":1587917,"p75_ns":2020209,"p90_ns":2020209,"ticks_per_pass":'
    '1}},"ticks":5,"timed_passes":3,"tokens_per_tick":2.0,"tpot":{"count":12,"iqr'
    '_ns":634729,"max_ns":2465729,"median_ns":1944667,"min_ns":1391667,"p25_ns":1'
    '468167,"p75_ns":2102896,"p90_ns":2430562},"ttft":{"count":12,"iqr_ns":105212'
    '5,"max_ns":3283959,"median_ns":2020209,"min_ns":1587917,"p25_ns":1685500,"p7'
    '5_ns":2737625,"p90_ns":3265833},"ttft_mean_ns":2338298.75,"wall":{"count":3,'
    '"iqr_ns":1830292,"max_ns":11812792,"median_ns":10426542,"min_ns":9982500,"p2'
    '5_ns":9982500,"p75_ns":11812792,"p90_ns":11812792},"workload":"control"},{"a'
    'dmission_prefill_tokens_mean":11.25,"batch_size":2,"device":"mps","e2e":{"co'
    'unt":12,"iqr_ns":3327542,"max_ns":8827542,"median_ns":5192542,"min_ns":28506'
    '25,"p25_ns":3525667,"p75_ns":6853209,"p90_ns":7186250},"hit_rate":0.0,"kv":{'
    '"computed_bytes":14848,"device_allocated_bytes":{"end":126208,"peak":126208,'
    '"start":113408},"full_recompute_bytes":14848,"reused_bytes":0,"tree_final_by'
    'tes":12288,"tree_peak_bytes":12288},"mode":"reuse-lpm","output_tokens":10,"o'
    'utput_tokens_per_second":989.197175485953,"output_tokens_per_second_range":['
    '809.5062586571635,1030.5205138505048],"passes":[{"load_after":[4.1318359375,'
    '5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4.340'
    '33203125],"position":23,"repeat":0,"tick_ns":[1948792,1576875,3635000,313637'
    '5,2056167]},{"load_after":[4.1318359375,5.00830078125,4.34033203125],"load_b'
    'efore":[4.1318359375,5.00830078125,4.34033203125],"position":22,"repeat":1,"'
    'tick_ns":[1526500,1324125,2808584,2668083,1376542]},{"load_after":[4.1318359'
    '375,5.00830078125,4.34033203125],"load_before":[4.1318359375,5.00830078125,4'
    '.34033203125],"position":21,"repeat":2,"tick_ns":[1563500,1359458,2836959,29'
    '67375,1381916]}],"plan":{"computed_prefill_tokens":29,"evicted_tokens":13,"f'
    'inal_cached_tokens":24,"hit_tokens":0,"inserted_tokens":37,"peak_cached_toke'
    'ns":24,"prompt_tokens":29,"requests_with_hits":0,"ticks":5},"side":"mps-cont'
    'rol-reuse-lpm-batch-2","slot_kv_bytes":19456,"tick_kinds":{"decode":{"count"'
    ':6,"iqr_ns":217417,"max_ns":2056167,"median_ns":1376542,"min_ns":1324125,"p2'
    '5_ns":1359458,"p75_ns":1576875,"p90_ns":2056167,"ticks_per_pass":2},"mixed":'
    '{"count":6,"iqr_ns":327791,"max_ns":3635000,"median_ns":2836959,"min_ns":266'
    '8083,"p25_ns":2808584,"p75_ns":3136375,"p90_ns":3635000,"ticks_per_pass":2},'
    '"prefill":{"count":3,"iqr_ns":422292,"max_ns":1948792,"median_ns":1563500,"m'
    'in_ns":1526500,"p25_ns":1526500,"p75_ns":1948792,"p90_ns":1948792,"ticks_per'
    '_pass":1}},"ticks":5,"timed_passes":3,"tokens_per_tick":2.0,"tpot":{"count":'
    '12,"iqr_ns":721666,"max_ns":2605937,"median_ns":2022312,"min_ns":1324125,"p2'
    '5_ns":1376542,"p75_ns":2098208,"p90_ns":2596271},"ttft":{"count":12,"iqr_ns"'
    ':1273459,"max_ns":3635000,"median_ns":1948792,"min_ns":1526500,"p25_ns":1563'
    '500,"p75_ns":2836959,"p90_ns":3136375},"ttft_mean_ns":2344163.3333333335,"wa'
    'll":{"count":3,"iqr_ns":2649375,"max_ns":12353209,"median_ns":10109208,"min_'
    'ns":9703834,"p25_ns":9703834,"p75_ns":12353209,"p90_ns":12353209},"workload"'
    ':"control"}],"summary":{"checked_passes":96,"checked_sequences":384,"devices'
    '":["cpu","mps"],"label":"host-specific in-process prefix KV reuse measuremen'
    't","load_average_after":[4.1318359375,5.00830078125,4.34033203125],"load_ave'
    'rage_before":[3.9697265625,4.99169921875,4.33056640625],"measured":true,"mis'
    'matched_sequences":0,"rows":[{"batch_size":2,"device":"cpu","hit_rate":0.0,"'
    'hit_tokens":0,"load_average_first_pass":[3.9697265625,4.99169921875,4.330566'
    '40625],"load_average_last_pass":[4.1318359375,5.00830078125,4.34033203125],"'
    'mode":"no-reuse","output_tokens_per_second":5271.120060301613,"side":"cpu-sh'
    'ared-system-prompt-no-reuse-batch-2","tpot_median_ns":212000,"tpot_p90_ns":4'
    '45750,"tree_peak_bytes":0,"ttft_iqr_ns":26208,"ttft_median_ns":445750,"ttft_'
    'p90_ns":614458,"workload":"shared-system-prompt"},{"batch_size":2,"device":"'
    'cpu","hit_rate":0.39344262295081966,"hit_tokens":24,"load_average_first_pass'
    '":[3.9697265625,4.99169921875,4.33056640625],"load_average_last_pass":[4.131'
    '8359375,5.00830078125,4.34033203125],"mode":"reuse-fcfs","output_tokens_per_'
    'second":5478.894992107347,"side":"cpu-shared-system-prompt-reuse-fcfs-batch-'
    '2","tpot_median_ns":225958,"tpot_p90_ns":447583,"tree_peak_bytes":12288,"ttf'
    't_iqr_ns":79791,"ttft_median_ns":424333,"ttft_p90_ns":531833,"workload":"sha'
    'red-system-prompt"},{"batch_size":2,"device":"cpu","hit_rate":0.393442622950'
    '81966,"hit_tokens":24,"load_average_first_pass":[3.9697265625,4.99169921875,'
    '4.33056640625],"load_average_last_pass":[4.1318359375,5.00830078125,4.340332'
    '03125],"mode":"reuse-lpm","output_tokens_per_second":5628.077855076996,"side'
    '":"cpu-shared-system-prompt-reuse-lpm-batch-2","tpot_median_ns":191542,"tpot'
    '_p90_ns":435208,"tree_peak_bytes":12288,"ttft_iqr_ns":61625,"ttft_median_ns"'
    ':365666,"ttft_p90_ns":435208,"workload":"shared-system-prompt"},{"batch_size'
    '":2,"device":"cpu","hit_rate":0.0,"hit_tokens":0,"load_average_first_pass":['
    '3.9697265625,4.99169921875,4.33056640625],"load_average_last_pass":[4.131835'
    '9375,5.00830078125,4.34033203125],"mode":"no-reuse","output_tokens_per_secon'
    'd":6292.109945812349,"side":"cpu-multi-turn-chat-no-reuse-batch-2","tpot_med'
    'ian_ns":172708,"tpot_p90_ns":418083,"tree_peak_bytes":0,"ttft_iqr_ns":136541'
    ',"ttft_median_ns":272709,"ttft_p90_ns":418083,"workload":"multi-turn-chat"},'
    '{"batch_size":2,"device":"cpu","hit_rate":0.4166666666666667,"hit_tokens":10'
    ',"load_average_first_pass":[3.9697265625,4.99169921875,4.33056640625],"load_'
    'average_last_pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"reuse-'
    'fcfs","output_tokens_per_second":6114.0241039286275,"side":"cpu-multi-turn-c'
    'hat-reuse-fcfs-batch-2","tpot_median_ns":183166,"tpot_p90_ns":417250,"tree_p'
    'eak_bytes":10240,"ttft_iqr_ns":131833,"ttft_median_ns":289833,"ttft_p90_ns":'
    '421750,"workload":"multi-turn-chat"},{"batch_size":2,"device":"cpu","hit_rat'
    'e":0.4166666666666667,"hit_tokens":10,"load_average_first_pass":[3.969726562'
    '5,4.99169921875,4.33056640625],"load_average_last_pass":[4.1318359375,5.0083'
    '0078125,4.34033203125],"mode":"reuse-lpm","output_tokens_per_second":6178.08'
    '3249671789,"side":"cpu-multi-turn-chat-reuse-lpm-batch-2","tpot_median_ns":1'
    '83625,"tpot_p90_ns":415583,"tree_peak_bytes":10240,"ttft_iqr_ns":138083,"ttf'
    't_median_ns":287084,"ttft_p90_ns":422375,"workload":"multi-turn-chat"},{"bat'
    'ch_size":2,"device":"cpu","hit_rate":0.0,"hit_tokens":0,"load_average_first_'
    'pass":[4.1318359375,5.00830078125,4.34033203125],"load_average_last_pass":[4'
    '.1318359375,5.00830078125,4.34033203125],"mode":"no-reuse","output_tokens_pe'
    'r_second":8023.178069979942,"side":"cpu-few-shot-no-reuse-batch-2","tpot_med'
    'ian_ns":164041,"tpot_p90_ns":175500,"tree_peak_bytes":0,"ttft_iqr_ns":22459,'
    '"ttft_median_ns":315291,"ttft_p90_ns":336916,"workload":"few-shot"},{"batch_'
    'size":2,"device":"cpu","hit_rate":0.38095238095238093,"hit_tokens":16,"load_'
    'average_first_pass":[4.1318359375,5.00830078125,4.34033203125],"load_average'
    '_last_pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"reuse-fcfs","'
    'output_tokens_per_second":7696.419027258151,"side":"cpu-few-shot-reuse-fcfs-'
    'batch-2","tpot_median_ns":182417,"tpot_p90_ns":195667,"tree_peak_bytes":1228'
    '8,"ttft_iqr_ns":22292,"ttft_median_ns":317667,"ttft_p90_ns":340500,"workload'
    '":"few-shot"},{"batch_size":2,"device":"cpu","hit_rate":0.38095238095238093,'
    '"hit_tokens":16,"load_average_first_pass":[4.1318359375,5.00830078125,4.3403'
    '3203125],"load_average_last_pass":[4.1318359375,5.00830078125,4.34033203125]'
    ',"mode":"reuse-lpm","output_tokens_per_second":7668.548301203536,"side":"cpu'
    '-few-shot-reuse-lpm-batch-2","tpot_median_ns":182125,"tpot_p90_ns":190834,"t'
    'ree_peak_bytes":12288,"ttft_iqr_ns":27625,"ttft_median_ns":300417,"ttft_p90_'
    'ns":330625,"workload":"few-shot"},{"batch_size":2,"device":"cpu","hit_rate":'
    '0.0,"hit_tokens":0,"load_average_first_pass":[4.1318359375,5.00830078125,4.3'
    '4033203125],"load_average_last_pass":[4.1318359375,5.00830078125,4.340332031'
    '25],"mode":"no-reuse","output_tokens_per_second":7068.591491253678,"side":"c'
    'pu-control-no-reuse-batch-2","tpot_median_ns":168750,"tpot_p90_ns":290187,"t'
    'ree_peak_bytes":0,"ttft_iqr_ns":98958,"ttft_median_ns":295959,"ttft_p90_ns":'
    '411625,"workload":"control"},{"batch_size":2,"device":"cpu","hit_rate":0.0,"'
    'hit_tokens":0,"load_average_first_pass":[4.1318359375,5.00830078125,4.340332'
    '03125],"load_average_last_pass":[4.1318359375,5.00830078125,4.34033203125],"'
    'mode":"reuse-fcfs","output_tokens_per_second":6650.222882219898,"side":"cpu-'
    'control-reuse-fcfs-batch-2","tpot_median_ns":192125,"tpot_p90_ns":307166,"tr'
    'ee_peak_bytes":12288,"ttft_iqr_ns":98333,"ttft_median_ns":311459,"ttft_p90_n'
    's":436625,"workload":"control"},{"batch_size":2,"device":"cpu","hit_rate":0.'
    '0,"hit_tokens":0,"load_average_first_pass":[4.1318359375,5.00830078125,4.340'
    '33203125],"load_average_last_pass":[4.1318359375,5.00830078125,4.34033203125'
    '],"mode":"reuse-lpm","output_tokens_per_second":6679.4689822159135,"side":"c'
    'pu-control-reuse-lpm-batch-2","tpot_median_ns":190375,"tpot_p90_ns":303041,"'
    'tree_peak_bytes":12288,"ttft_iqr_ns":92542,"ttft_median_ns":309792,"ttft_p90'
    '_ns":429375,"workload":"control"},{"batch_size":2,"device":"mps","hit_rate":'
    '0.0,"hit_tokens":0,"load_average_first_pass":[4.1318359375,5.00830078125,4.3'
    '4033203125],"load_average_last_pass":[4.1318359375,5.00830078125,4.340332031'
    '25],"mode":"no-reuse","output_tokens_per_second":368.7825565850735,"side":"m'
    'ps-shared-system-prompt-no-reuse-batch-2","tpot_median_ns":2265334,"tpot_p90'
    '_ns":7125041,"tree_peak_bytes":0,"ttft_iqr_ns":1054001,"ttft_median_ns":7125'
    '041,"ttft_p90_ns":7813792,"workload":"shared-system-prompt"},{"batch_size":2'
    ',"device":"mps","hit_rate":0.39344262295081966,"hit_tokens":24,"load_average'
    '_first_pass":[4.1318359375,5.00830078125,4.34033203125],"load_average_last_p'
    'ass":[4.1318359375,5.00830078125,4.34033203125],"mode":"reuse-fcfs","output_'
    'tokens_per_second":460.61527043004014,"side":"mps-shared-system-prompt-reuse'
    '-fcfs-batch-2","tpot_median_ns":3835375,"tpot_p90_ns":5881834,"tree_peak_byt'
    'es":12288,"ttft_iqr_ns":3616125,"ttft_median_ns":2801583,"ttft_p90_ns":73590'
    '00,"workload":"shared-system-prompt"},{"batch_size":2,"device":"mps","hit_ra'
    'te":0.39344262295081966,"hit_tokens":24,"load_average_first_pass":[4.1318359'
    '375,5.00830078125,4.34033203125],"load_average_last_pass":[4.1318359375,5.00'
    '830078125,4.34033203125],"mode":"reuse-lpm","output_tokens_per_second":813.9'
    '179977617255,"side":"mps-shared-system-prompt-reuse-lpm-batch-2","tpot_media'
    'n_ns":2051958,"tpot_p90_ns":3156770,"tree_peak_bytes":12288,"ttft_iqr_ns":68'
    '6167,"ttft_median_ns":2369667,"ttft_p90_ns":4077959,"workload":"shared-syste'
    'm-prompt"},{"batch_size":2,"device":"mps","hit_rate":0.0,"hit_tokens":0,"loa'
    'd_average_first_pass":[4.1318359375,5.00830078125,4.34033203125],"load_avera'
    'ge_last_pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"no-reuse","'
    'output_tokens_per_second":444.6132393907056,"side":"mps-multi-turn-chat-no-r'
    'euse-batch-2","tpot_median_ns":3470125,"tpot_p90_ns":7797709,"tree_peak_byte'
    's":0,"ttft_iqr_ns":1047751,"ttft_median_ns":5539333,"ttft_p90_ns":7797709,"w'
    'orkload":"multi-turn-chat"},{"batch_size":2,"device":"mps","hit_rate":0.4166'
    '666666666667,"hit_tokens":10,"load_average_first_pass":[4.1318359375,5.00830'
    '078125,4.34033203125],"load_average_last_pass":[4.1318359375,5.00830078125,4'
    '.34033203125],"mode":"reuse-fcfs","output_tokens_per_second":546.60490031293'
    '12,"side":"mps-multi-turn-chat-reuse-fcfs-batch-2","tpot_median_ns":1762041,'
    '"tpot_p90_ns":6515167,"tree_peak_bytes":10240,"ttft_iqr_ns":4510917,"ttft_me'
    'dian_ns":2904292,"ttft_p90_ns":7684292,"workload":"multi-turn-chat"},{"batch'
    '_size":2,"device":"mps","hit_rate":0.4166666666666667,"hit_tokens":10,"load_'
    'average_first_pass":[4.1318359375,5.00830078125,4.34033203125],"load_average'
    '_last_pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"reuse-lpm","o'
    'utput_tokens_per_second":822.5121577578319,"side":"mps-multi-turn-chat-reuse'
    '-lpm-batch-2","tpot_median_ns":1800625,"tpot_p90_ns":3032166,"tree_peak_byte'
    's":10240,"ttft_iqr_ns":1364666,"ttft_median_ns":2038667,"ttft_p90_ns":328641'
    '7,"workload":"multi-turn-chat"},{"batch_size":2,"device":"mps","hit_rate":0.'
    '0,"hit_tokens":0,"load_average_first_pass":[4.1318359375,5.00830078125,4.340'
    '33203125],"load_average_last_pass":[4.1318359375,5.00830078125,4.34033203125'
    '],"mode":"no-reuse","output_tokens_per_second":546.8755933979963,"side":"mps'
    '-few-shot-no-reuse-batch-2","tpot_median_ns":1655250,"tpot_p90_ns":2837416,"'
    'tree_peak_bytes":0,"ttft_iqr_ns":896333,"ttft_median_ns":5366125,"ttft_p90_n'
    's":6130750,"workload":"few-shot"},{"batch_size":2,"device":"mps","hit_rate":'
    '0.38095238095238093,"hit_tokens":16,"load_average_first_pass":[4.1318359375,'
    '5.00830078125,4.34033203125],"load_average_last_pass":[4.1318359375,5.008300'
    '78125,4.34033203125],"mode":"reuse-fcfs","output_tokens_per_second":664.3312'
    '715935343,"side":"mps-few-shot-reuse-fcfs-batch-2","tpot_median_ns":1604541,'
    '"tpot_p90_ns":3237500,"tree_peak_bytes":12288,"ttft_iqr_ns":4198500,"ttft_me'
    'dian_ns":2069083,"ttft_p90_ns":6300458,"workload":"few-shot"},{"batch_size":'
    '2,"device":"mps","hit_rate":0.38095238095238093,"hit_tokens":16,"load_averag'
    'e_first_pass":[4.1318359375,5.00830078125,4.34033203125],"load_average_last_'
    'pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"reuse-lpm","output_'
    'tokens_per_second":941.6524913090707,"side":"mps-few-shot-reuse-lpm-batch-2"'
    ',"tpot_median_ns":1550667,"tpot_p90_ns":1772291,"tree_peak_bytes":12288,"ttf'
    't_iqr_ns":762292,"ttft_median_ns":1879333,"ttft_p90_ns":2543666,"workload":"'
    'few-shot"},{"batch_size":2,"device":"mps","hit_rate":0.0,"hit_tokens":0,"loa'
    'd_average_first_pass":[4.1318359375,5.00830078125,4.34033203125],"load_avera'
    'ge_last_pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"no-reuse","'
    'output_tokens_per_second":510.3104136596626,"side":"mps-control-no-reuse-bat'
    'ch-2","tpot_median_ns":1973291,"tpot_p90_ns":4431312,"tree_peak_bytes":0,"tt'
    'ft_iqr_ns":2043250,"ttft_median_ns":4500375,"ttft_p90_ns":7237666,"workload"'
    ':"control"},{"batch_size":2,"device":"mps","hit_rate":0.0,"hit_tokens":0,"lo'
    'ad_average_first_pass":[4.1318359375,5.00830078125,4.34033203125],"load_aver'
    'age_last_pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"reuse-fcfs'
    '","output_tokens_per_second":959.0907512768855,"side":"mps-control-reuse-fcf'
    's-batch-2","tpot_median_ns":1944667,"tpot_p90_ns":2430562,"tree_peak_bytes":'
    '12288,"ttft_iqr_ns":1052125,"ttft_median_ns":2020209,"ttft_p90_ns":3265833,"'
    'workload":"control"},{"batch_size":2,"device":"mps","hit_rate":0.0,"hit_toke'
    'ns":0,"load_average_first_pass":[4.1318359375,5.00830078125,4.34033203125],"'
    'load_average_last_pass":[4.1318359375,5.00830078125,4.34033203125],"mode":"r'
    'euse-lpm","output_tokens_per_second":989.197175485953,"side":"mps-control-re'
    'use-lpm-batch-2","tpot_median_ns":2022312,"tpot_p90_ns":2596271,"tree_peak_b'
    'ytes":12288,"ttft_iqr_ns":1273459,"ttft_median_ns":1948792,"ttft_p90_ns":313'
    '6375,"workload":"control"}],"skipped":{},"timed_passes":72},"timer":"time.pe'
    'rf_counter_ns","verification":{"cannot_recompute":["the tick_ns of each pass'
    ": checked for form, then used for every statistic and fit; the CPU that veri"
    'fies cannot observe them again","the reference outputs: checked for count, l'
    "ength and vocabulary, then used for the chat prompts and the tree keys; the "
    'verifier has no model to generate them","the model digest, the reference lea'
    "ds and the token check of each pass: each lead must be above zero, the count"
    's complete and the mismatches zero","the MPS allocator readings: checked for'
    ' form only","the environment, the load averages and the elapsed times: check'
    'ed for form and bounds only"],"recomputed":["the config through its parser, '
    'and its digest","the prompts of each workload from the SHA-256 draw rules, w'
    'ith the chat history from the reference outputs, and each workload digest","'
    "the schedule of each workload, mode and batch size, with a token trie and a "
    "scheduler of the verifier's own: each admission, hit, insert, eviction and t"
    'ree count","the parameter count and the KV bytes per token, with closed form'
    's of the verifier\'s own","the rotation order of the timed passes and every p'
    'ass count","each TTFT, TPOT and end-to-end latency, each nearest-rank statis'
    "tic, each throughput and its range and the tick-kind statistics, from the ra"
    'w tick durations","each least-squares fit and each TTFT explanation, with ex'
    'act fractions","each KV byte count from the token counts, and the check that'
    " each tree byte reading equals its cached tokens times the KV bytes per toke"
    'n","the digest and the lengths of the reference outputs","the summary and th'
    'e SHA-256 seal"]},"workloads":[{"min_lead":0.0004905611276626587,"output_tok'
    'ens":9,"outputs":[[23,4],[43,47,45],[26,58],[20,41]],"outputs_sha256":"7c53c'
    'd69d0fe055576455bdbd07a214402c0093632356f745395730262c59863","prompt_tokens"'
    ':61,"requests":4,"workload":"shared-system-prompt","workload_sha256":"2960c7'
    '73d59eb6d06baa6e6368332120eceee4aa58994f2a5809a0dcb27b271e"},{"min_lead":0.0'
    '007300525903701782,"output_tokens":10,"outputs":[[62,17],[27,6,23],[9,14],[0'
    ',2,29]],"outputs_sha256":"1b069a62402b94ce79d44d6badec188e0ad85f250efd7196a8'
    '874825e2554010","prompt_tokens":24,"requests":4,"workload":"multi-turn-chat"'
    ',"workload_sha256":"3985cb9d01741edc745ca3e19a0596823252fae7b1fbc26600babd25'
    '05d3c014"},{"min_lead":0.002930581569671631,"output_tokens":9,"outputs":[[45'
    ',56],[48,2],[50,21],[22,13,13]],"outputs_sha256":"0ea8c85484f08ef6debb8f4488'
    '7125d87abe932532dea2414aafffe471f076a8","prompt_tokens":42,"requests":4,"wor'
    'kload":"few-shot","workload_sha256":"669dd0b1700f4cedd783e1f863b31f9be0cdec8'
    '84a2b43374642243961fe0dfc"},{"min_lead":0.003191441297531128,"output_tokens"'
    ':10,"outputs":[[59,38,48],[14,4],[36,14,33],[43,47]],"outputs_sha256":"3d72b'
    '8737efd5aeeead47e2941aa7286a33ffbc1ce9d657e7578e427c9e88910","prompt_tokens"'
    ':29,"requests":4,"workload":"control","workload_sha256":"38bc067b15e9836d4af'
    '38fe3fc1840700d45f1281e6804b7280a1c479b9c1542"}]}'
)


def recorded():
    return json.loads(RECORDED_REPORT_JSON)


def write_files(tmp_path):
    report = tmp_path / "recorded.json"
    report.write_text(RECORDED_REPORT_JSON + "\n", encoding="ascii")
    config = tmp_path / "recorded-config.json"
    config.write_text(json.dumps(recorded_mapping(), indent=2), encoding="utf-8")
    return report, config


def test_the_recorded_report_is_canonical_and_keeps_its_digest():
    report = recorded()

    assert canonical_json_bytes(report).decode("ascii") == RECORDED_REPORT_JSON
    assert report[DIGEST_FIELD] == RECORDED_SHA256
    assert report["config_sha256"] == recorded_config().fingerprint()
    assert "/Users/" not in RECORDED_REPORT_JSON


def test_the_recorded_report_verifies_against_its_config():
    summary = verify_report(recorded(), config=recorded_config())

    assert summary["report_sha256"] == RECORDED_SHA256
    assert summary["measured"] is True
    assert summary["scope"] == "local_engine_this_host"
    assert summary["devices"] == ["cpu", "mps"]
    assert summary["skipped"] == {}
    assert summary["timed_passes"] == 72
    assert summary["checked_passes"] == 96
    assert summary["checked_sequences"] == 384
    assert summary["mismatched_sequences"] == 0


def test_the_cli_and_the_reader_verify_the_recorded_file(tmp_path, capsys):
    report, config = write_files(tmp_path)

    assert main(["verify", "--report", str(report), "--config", str(config)]) == EXIT_OK
    assert capsys.readouterr().out.startswith(
        f"verified_radix_serve_measurement={RECORDED_SHA256} devices=cpu,mps "
        "skipped=none timed_passes=72 checked_passes=96 checked_sequences=384 "
        "mismatched_sequences=0"
    )
    _, summary = load_report(report, config=recorded_config())
    assert summary["report_sha256"] == RECORDED_SHA256


def test_in_this_recording_only_the_control_prompts_never_hit():
    rows = recorded()["summary"]["rows"]
    hits = {(row["device"], row["workload"], row["mode"]): row for row in rows}

    assert len(rows) == 24
    for (device, workload, mode), row in hits.items():
        if mode == "no-reuse" or workload == "control":
            assert row["hit_tokens"] == 0 and row["hit_rate"] == 0
        else:
            assert row["hit_tokens"] > 0 and 0 < row["hit_rate"] < 1
        # The plan of a side does not depend on its device.
        assert row["hit_tokens"] == hits[("cpu", workload, mode)]["hit_tokens"]


def test_each_tree_reading_is_its_cached_tokens_times_the_kv_bytes():
    report = recorded()
    per_token = report["model"]["kv_bytes_per_token"]

    # Two layers, a key and a value, 32 channels, 4 bytes per float32 value.
    assert per_token == 2 * 2 * 32 * 4
    for side in report["sides"]:
        kv, plan = side["kv"], side["plan"]
        assert kv["tree_peak_bytes"] == plan["peak_cached_tokens"] * per_token
        assert kv["tree_final_bytes"] == plan["final_cached_tokens"] * per_token
        assert kv["full_recompute_bytes"] == plan["prompt_tokens"] * per_token
        assert (kv["device_allocated_bytes"] is None) == (side["device"] == "cpu")
        if side["mode"] == "no-reuse":
            assert kv["tree_peak_bytes"] == 0 and kv["reused_bytes"] == 0


def test_a_resealed_edit_of_the_recorded_report_fails(tmp_path):
    report = recorded()
    unsigned = {key: value for key, value in report.items() if key != DIGEST_FIELD}
    edited = copy.deepcopy(unsigned)
    side = next(item for item in edited["sides"] if item["side"] == EDITED_SIDE)
    side["passes"][0]["tick_ns"][0] += 1
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(seal_report(edited), sort_keys=True), encoding="ascii")

    with pytest.raises(RadixServeVerificationError, match=f"side {EDITED_SIDE}"):
        verify_report(seal_report(edited))
    assert main(["verify", "--report", str(path)]) == EXIT_REJECTED


def test_the_cli_verifies_the_recorded_file_without_torch_or_getloadavg(tmp_path):
    report, config = write_files(tmp_path)
    code = (
        "import os, sys; del os.getloadavg; sys.modules['torch'] = None; "
        "from ai_journey.radix_serve_cli import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, "verify"]
        + ["--report", str(report), "--config", str(config)],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.returncode == EXIT_OK, result.stderr
    assert result.stdout.startswith(
        f"verified_radix_serve_measurement={RECORDED_SHA256}"
    )
