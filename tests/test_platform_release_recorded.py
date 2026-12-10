"""Two real Day 90 audits of commit bcbe8a37 of this branch, verified on any host.

``RECORDED_AUDIT_JSON`` is the canonical report that
``python -m ai_journey.platform_release_cli audit`` wrote on 2026-12-07 from
08:14:02 to 08:14:49 UTC, under the shared timing lock, on an Apple M3 Pro.
The checkout was clean at commit bcbe8a37. The audit built the wheel of that
commit and made a new venv. Pip installed the wheel and numpy 1.26.4 there
from a local wheelhouse with no index. Then the 22 component steps ran in that
venv. All 29 steps passed, and each of the 14 pinned seals matched.

``SECOND_AUDIT_JSON`` is the report of a second audit of the same commit. It
ran on 2026-12-07 from 19:06:04 to 19:07:03 UTC in a new clone, under the same
lock. Its wheel has the same SHA-256 as the wheel of the first audit. An
earlier second audit, from 08:15:00 to 08:15:48 UTC, printed the same wheel
SHA-256, but its report file was not kept.

Later commits of this branch changed files in ``src``. So no recorded audit
is of the last commit of the branch.

The reports are here to be verified, also on a host without numpy or torch.
Their times and load averages describe those moments on that host only.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ai_journey.kernel_launch_io import canonical_json_bytes, canonical_sha256
from ai_journey.platform_release_cli import EXIT_OK, EXIT_REJECTED, main
from ai_journey.platform_release_config import load_config
from ai_journey.platform_release_io import PlatformReleaseVerificationError
from ai_journey.platform_release_verify import verified_line, verify_report

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "config/day-90-platform-release.json"
# The report seal: the SHA-256 of the canonical JSON of the report without its
# report_sha256 field. It is not a SHA-256 of a file.
RECORDED_SHA256 = "941a67e8c97b04efc17aa845d780f69058d8c3c8483e863331ea555540d0a570"
RECORDED_COMMIT = "bcbe8a37257350c6899e609f219d6f4ad53b1398"
RECORDED_WHEEL_SHA256 = (
    "2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d"
)
# The seal of the report of the second audit of the same commit.
SECOND_SHA256 = "ca77df1c358f2a2968979aabaa5174d860adf0b5f2c0261674f265e42f8498bf"
NUMPY_WHEEL_SHA256 = "edd8b5fe47dab091176d21bb6de568acdd906d1887a4584a15a9a96a1dca06ef"
# The canonical report, byte for byte, without its final newline.
RECORDED_AUDIT_JSON = (
    '{"audit_python":{"build_version":"1.2.2.post1","implementation":"CPython","i'
    'n_virtual_environment":true,"setuptools_version":"84.2.1","version":"3.11.14'
    '"},"commit":{"commit":"bcbe8a37257350c6899e609f219d6f4ad53b1398","commit_tim'
    'e":1796631216,"dirty":false,"dirty_entries":0,"tree":"a4706edabb0c058ffbfddf'
    '41c54af8b585c8c94d"},"config":{"mapping":{"name":"day-90-platform-release","'
    'numpy":{"index_url":"https://pypi.org/simple","requirement":"numpy>=1.24,<2"'
    '},"schema_version":1,"statement":"A clean-environment reproduction audit of '
    "the inference platform labs of this repository. The audit exports the commit"
    ", builds its wheel, makes a new virtual environment with the wheel and numpy"
    " only, and runs each step with the installed console scripts from a director"
    "y outside the repository. No step needs torch, a GPU, vLLM, SGLang or a netw"
    'ork.","steps":[{"after":[],"args":["waste","--config","{source}/config/day-8'
    '6-paged-kv.json","--output","{work}/paged-kv.json"],"command":"ai-journey-pa'
    'ged-kv","component":"day-86-paged-kv","fields":null,"id":"paged-kv-waste","s'
    'ame_seal_as":null,"seal":"886ac51944aacc8de3eff5d6d2714556ee073b985643cc56cb'
    '231ac2841b1814"},{"after":["paged-kv-waste"],"args":["verify","--report","{w'
    'ork}/paged-kv.json","--config","{source}/config/day-86-paged-kv.json"],"comm'
    'and":"ai-journey-paged-kv","component":"day-86-paged-kv","fields":null,"id":'
    '"paged-kv-verify","same_seal_as":null,"seal":"886ac51944aacc8de3eff5d6d27145'
    '56ee073b985643cc56cb231ac2841b1814"},{"after":[],"args":["disaggregate","--c'
    'onfig","{source}/config/day-87-prefix-cache.json","--output","{work}/prefix-'
    'cache.json"],"command":"ai-journey-prefix-cache","component":"day-87-prefix-'
    'cache","fields":null,"id":"prefix-cache-disaggregate","same_seal_as":null,"s'
    'eal":"b1b9c10b51a54928d7dcb4dee41ce02ebbcc01a6103f996f966ded53781f7652"},{"a'
    'fter":["prefix-cache-disaggregate"],"args":["verify","--report","{work}/pref'
    'ix-cache.json","--config","{source}/config/day-87-prefix-cache.json"],"comma'
    'nd":"ai-journey-prefix-cache","component":"day-87-prefix-cache","fields":nul'
    'l,"id":"prefix-cache-verify","same_seal_as":null,"seal":"b1b9c10b51a54928d7d'
    'cb4dee41ce02ebbcc01a6103f996f966ded53781f7652"},{"after":[],"args":["cost","'
    '--config","{source}/config/day-88-spec-theory.json","--output","{work}/spec-'
    'theory.json"],"command":"ai-journey-spec-theory","component":"day-88-spec-th'
    'eory","fields":null,"id":"spec-theory-cost","same_seal_as":null,"seal":"3310'
    '7336763433169a254141b2bfe883f4739538961c2eb1e6cc7e2069e49f43"},{"after":["sp'
    'ec-theory-cost"],"args":["verify","--report","{work}/spec-theory.json","--co'
    'nfig","{source}/config/day-88-spec-theory.json"],"command":"ai-journey-spec-'
    'theory","component":"day-88-spec-theory","fields":null,"id":"spec-theory-ver'
    'ify","same_seal_as":null,"seal":"33107336763433169a254141b2bfe883f4739538961'
    'c2eb1e6cc7e2069e49f43"},{"after":[],"args":["schedule","--config","{source}/'
    'config/day-89-radix-cache.json","--output","{work}/radix-cache.json"],"comma'
    'nd":"ai-journey-radix-cache","component":"day-89-radix-cache","fields":null,'
    '"id":"radix-cache-schedule","same_seal_as":null,"seal":"479c37aa97386bab2b58'
    'c4f54ac7422005e3a913c56ec36203a57fab336f0374"},{"after":["radix-cache-schedu'
    'le"],"args":["verify","--report","{work}/radix-cache.json","--config","{sour'
    'ce}/config/day-89-radix-cache.json"],"command":"ai-journey-radix-cache","com'
    'ponent":"day-89-radix-cache","fields":null,"id":"radix-cache-verify","same_s'
    'eal_as":null,"seal":"479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fa'
    'b336f0374"},{"after":[],"args":["verify","--report","{source}/config/day-90-'
    'recorded-serve-load-report.json","--config","{source}/config/day-90-recorded'
    '-serve-load-config.json"],"command":"ai-journey-serve-load","component":"day'
    '-87-serve-load","fields":null,"id":"serve-load-verify-recorded","same_seal_a'
    's":null,"seal":"3df3156ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a9e8cd689'
    'c667"},{"after":[],"args":["verify","--report","{source}/config/day-90-recor'
    'ded-spec-decode-report.json","--config","{source}/config/day-90-recorded-spe'
    'c-decode-config.json"],"command":"ai-journey-spec-decode","component":"day-8'
    '8-spec-decode","fields":null,"id":"spec-decode-verify-recorded","same_seal_a'
    's":null,"seal":"9af977348a2539490e2cf2ea141d30c02e3df217e89c0bc8f3f7c5bd3763'
    'd93f"},{"after":[],"args":["verify","--report","{source}/config/day-90-recor'
    'ded-radix-serve-report.json","--config","{source}/config/day-90-recorded-rad'
    'ix-serve-config.json"],"command":"ai-journey-radix-serve","component":"day-8'
    '9-radix-serve","fields":null,"id":"radix-serve-verify-recorded","same_seal_a'
    's":null,"seal":"7b8c30fc0754be6bfac9a7d93d60170962b6b438b5696954db87336d68d2'
    'b4ea"},{"after":[],"args":["verify","--report","{source}/config/day-90-recor'
    'ded-metal-paged-report.json","--config","{source}/config/day-90-recorded-met'
    'al-paged-config.json"],"command":"ai-journey-metal-paged","component":"day-8'
    '6-metal-paged","fields":null,"id":"metal-paged-verify-recorded","same_seal_a'
    's":null,"seal":"870913aee97bb39bfd1c027f1eb26d3b34544861127e0aa6e234260d29dc'
    '7fb1"},{"after":[],"args":["run","--source","{source}/data/day-19-demo-names'
    '.txt","--config","{source}/config/day-70-serving-recovery.json","--run-dir",'
    '"{work}/serving"],"command":"ai-journey-serving-recovery","component":"day-7'
    '0-serving-recovery","fields":{"duplicate_executions":0,"recovered":true,"req'
    'uests":48,"verified":true},"id":"serving-recovery-run","same_seal_as":null,"'
    'seal":null},{"after":["serving-recovery-run"],"args":["verify","--run-dir","'
    '{work}/serving"],"command":"ai-journey-serving-recovery","component":"day-70'
    '-serving-recovery","fields":{"recovered":true,"verified":true},"id":"serving'
    '-recovery-verify","same_seal_as":"serving-recovery-run","seal":null},{"after'
    '":[],"args":["run","--source","{source}/data/day-19-demo-names.txt","--confi'
    'g","{source}/config/day-70-worker-recovery.json","--run-dir","{work}/worker"'
    '],"command":"ai-journey-recovery","component":"day-70-worker-recovery","fiel'
    'ds":{"loss_assessment.duplicated_committed_items":0,"loss_assessment.final_i'
    'tems":20,"loss_assessment.omitted_items":0},"id":"worker-recovery-run","same'
    '_seal_as":null,"seal":null},{"after":["worker-recovery-run"],"args":["verify'
    '","--run-dir","{work}/worker"],"command":"ai-journey-recovery","component":"'
    'day-70-worker-recovery","fields":{"loss_assessment.omitted_items":0},"id":"w'
    'orker-recovery-verify","same_seal_as":"worker-recovery-run","seal":null},{"a'
    'fter":["serving-recovery-verify","worker-recovery-verify"],"args":["export",'
    '"--config","{source}/config/day-73-telemetry-metrics.json","--serving-run-di'
    'r","{work}/serving","--worker-run-dir","{work}/worker","--output-dir","{work'
    '}/metrics"],"command":"ai-journey-telemetry-metrics","component":"day-73-tel'
    'emetry","fields":{"families":28,"verified":true},"id":"telemetry-metrics-exp'
    'ort","same_seal_as":null,"seal":null},{"after":["telemetry-metrics-export"],'
    '"args":["verify","--output-dir","{work}/metrics","--serving-run-dir","{work}'
    '/serving","--worker-run-dir","{work}/worker","--config","{source}/config/day'
    '-73-telemetry-metrics.json"],"command":"ai-journey-telemetry-metrics","compo'
    'nent":"day-73-telemetry","fields":{"verified":true},"id":"telemetry-metrics-'
    'verify","same_seal_as":"telemetry-metrics-export","seal":null},{"after":["se'
    'rving-recovery-verify","worker-recovery-verify"],"args":["export","--config"'
    ',"{source}/config/day-73-telemetry-traces.json","--serving-run-dir","{work}/'
    'serving","--worker-run-dir","{work}/worker","--output-dir","{work}/traces"],'
    '"command":"ai-journey-telemetry-traces","component":"day-73-telemetry","fiel'
    'ds":{"verified":true},"id":"telemetry-traces-export","same_seal_as":null,"se'
    'al":null},{"after":["telemetry-traces-export"],"args":["verify","--report","'
    '{work}/traces/report.json","--serving-run-dir","{work}/serving","--worker-ru'
    'n-dir","{work}/worker","--config","{source}/config/day-73-telemetry-traces.j'
    'son"],"command":"ai-journey-telemetry-traces","component":"day-73-telemetry"'
    ',"fields":{"verified":true},"id":"telemetry-traces-verify","same_seal_as":"t'
    'elemetry-traces-export","seal":null},{"after":[],"args":["dashboard","--conf'
    'ig","{source}/config/day-73-telemetry-traces.json","--output-dir","{work}/da'
    'shboard"],"command":"ai-journey-telemetry-traces","component":"day-73-teleme'
    'try","fields":{"panels":7,"verified":true},"id":"telemetry-dashboard","same_'
    'seal_as":null,"seal":"6ebb4c79439df3aa0dbfb95cad6fa02f7e853dd6a899fcc9929c40'
    '2c22a69acd"},{"after":["telemetry-dashboard"],"args":["verify","--report","{'
    'work}/dashboard/report.json","--config","{source}/config/day-73-telemetry-tr'
    'aces.json"],"command":"ai-journey-telemetry-traces","component":"day-73-tele'
    'metry","fields":{"verified":true},"id":"telemetry-dashboard-verify","same_se'
    'al_as":"telemetry-dashboard","seal":"6ebb4c79439df3aa0dbfb95cad6fa02f7e853dd'
    '6a899fcc9929c402c22a69acd"}]},"name":"day-90-platform-release","sha256":"671'
    '8b63f316a297cd3fbe7b396cd8b7ba8417c2062b91b947de88da038558ba0"},"environment'
    '":{"ai_journey_file":"lib/python3.11/site-packages/ai_journey/__init__.py","'
    'ai_journey_in_prefix":true,"executable_in_prefix":true,"numpy_in_prefix":tru'
    'e,"numpy_version":"1.26.4","path_entries_in_other_site_packages":0,"path_ent'
    'ries_in_repository":0,"prefix_differs_from_base_prefix":true,"python_impleme'
    'ntation":"CPython","python_version":"3.11.14","torch_found":false,"user_site'
    '_enabled":false},"evidence_boundary":"One host ran this audit on one commit,'
    " with CPU code paths only. The new environment held the wheel, numpy and the"
    " pip tools, and no torch. The audit verified the recorded measured reports a"
    'gain, but it did not measure them again.","finished_utc":"2026-12-07T08:14:4'
    '9Z","host":{"cpu_count":11,"cpu_model":"Apple M3 Pro","cpu_model_source":"sy'
    'sctl machdep.cpu.brand_string","machine":"arm64","memory_bytes":19327352832,'
    '"memory_source":"sysctl hw.memsize","platform":"macOS-27.2.1-arm64-arm-64bit'
    '","release":"27.2.0","system":"Darwin"},"load_average_after":[2.95,3.05,3.64'
    '],"load_average_before":[3.0,3.05,3.67],"numpy_source":{"index_url":null,"ki'
    'nd":"find-links","requirement":"numpy>=1.24,<2","wheels":[{"bytes":13997127,'
    '"file":"numpy-1.26.4-cp311-cp311-macosx_11_0_arm64.whl","sha256":"edd8b5fe47'
    'dab091176d21bb6de568acdd906d1887a4584a15a9a96a1dca06ef"}]},"pip_freeze":["aj'
    "ay-ai-journey @ file://{output}/dist/ajay_ai_journey-0.1.0-py3-none-any.whl#"
    'sha256=2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d","nu'
    'mpy==1.26.4","pip==24.0","setuptools==79.0.1"],"report":"day-90-platform-aud'
    'it","report_sha256":"941a67e8c97b04efc17aa845d780f69058d8c3c8483e863331ea555'
    '540d0a570","schema_version":1,"started_utc":"2026-12-07T08:14:02Z","step_env'
    'ironment":{"HOME":"{output}/home","PATH":"{venv}/bin","TMPDIR":"{output}/tmp'
    '","cwd":"{work}","variables":["HOME","PATH","PIP_CONFIG_FILE","PYTHONUTF8","'
    'TMPDIR"]},"steps":[{"argv":["/usr/bin/git","-C","{repository}","archive","--'
    'format=tar","--output={output}/source.tar","HEAD"],"component":null,"elapsed'
    '_seconds":0.61,"error":null,"exit_code":0,"id":"source-archive","kind":"setu'
    'p","last_stderr_line":null,"last_stdout_line":null,"ran":true,"reason":null,'
    '"seal":null,"status":"passed"},{"argv":["{home}/.venvs/ai-journey-311/bin/py'
    'thon","-m","build","--wheel","--no-isolation","--outdir","{output}/dist","{s'
    'ource}"],"component":null,"elapsed_seconds":9.59,"error":null,"exit_code":0,'
    '"id":"build-wheel","kind":"setup","last_stderr_line":null,"last_stdout_line"'
    ':"Successfully built ajay_ai_journey-0.1.0-py3-none-any.whl","ran":true,"rea'
    'son":null,"seal":null,"status":"passed"},{"argv":["{home}/.venvs/ai-journey-'
    '311/bin/python","-m","venv","{venv}"],"component":null,"elapsed_seconds":2.1'
    '2,"error":null,"exit_code":0,"id":"create-venv","kind":"setup","last_stderr_'
    'line":null,"last_stdout_line":null,"ran":true,"reason":null,"seal":null,"sta'
    'tus":"passed"},{"argv":["{venv}/bin/python","-m","pip","install","--no-deps"'
    ',"--no-index","--no-cache-dir","--disable-pip-version-check","--no-input","{'
    'output}/dist/ajay_ai_journey-0.1.0-py3-none-any.whl"],"component":null,"elap'
    'sed_seconds":2.19,"error":null,"exit_code":0,"id":"install-wheel","kind":"se'
    'tup","last_stderr_line":null,"last_stdout_line":"Successfully installed ajay'
    '-ai-journey-0.1.0","ran":true,"reason":null,"seal":null,"status":"passed"},{'
    '"argv":["{venv}/bin/python","-m","pip","install","--no-cache-dir","--disable'
    '-pip-version-check","--no-input","--only-binary=:all:","--no-index","--find-'
    'links","{wheelhouse}","numpy>=1.24,<2"],"component":null,"elapsed_seconds":1'
    '.5,"error":null,"exit_code":0,"id":"install-numpy","kind":"setup","last_stde'
    'rr_line":"ajay-ai-journey 0.1.0 requires torch<3,>=2.2, which is not install'
    'ed.","last_stdout_line":"Successfully installed numpy-1.26.4","ran":true,"re'
    'ason":null,"seal":null,"status":"passed"},{"argv":["{venv}/bin/python","{out'
    'put}/isolation_probe.py","{repository}","{home}/.venvs/ai-journey-311/lib/py'
    'thon3.11/site-packages","{home}/.local/lib/python3.11/site-packages","{home}'
    "/.local/share/uv/python/cpython-3.11.14-macos-aarch64-none/lib/python3.11/si"
    'te-packages"],"component":null,"elapsed_seconds":2.0,"error":null,"exit_code'
    '":0,"id":"probe-isolation","kind":"setup","last_stderr_line":null,"last_stdo'
    'ut_line":"{\\"ai_journey_file\\": \\"lib/python3.11/site-packages/ai_journey/__'
    'init__.py\\", \\"ai_journey_in_prefix\\": true, \\"executable_in_prefix\\": true,'
    ' \\"numpy_in_prefix\\": true, \\"numpy_version\\": \\"1.26.4\\", \\"path_entries_in'
    '_other_site_packages\\": 0, \\"path_entries_in_repository\\": 0, \\"prefix_diffe'
    'rs_from_base_prefix\\": true, \\"python_implementation\\": \\"CPython\\", \\"pytho'
    'n_version\\": \\"3.11.14\\", \\"torch_found\\": false, \\"user_site_enabled\\": fal'
    'se}","ran":true,"reason":null,"seal":null,"status":"passed"},{"argv":["{venv'
    '}/bin/python","-m","pip","freeze","--all","--disable-pip-version-check"],"co'
    'mponent":null,"elapsed_seconds":0.43,"error":null,"exit_code":0,"id":"pip-fr'
    'eeze","kind":"setup","last_stderr_line":null,"last_stdout_line":"setuptools='
    '=79.0.1","ran":true,"reason":null,"seal":null,"status":"passed"},{"argv":["{'
    'venv}/bin/ai-journey-paged-kv","waste","--config","{source}/config/day-86-pa'
    'ged-kv.json","--output","{work}/paged-kv.json"],"component":"day-86-paged-kv'
    '","elapsed_seconds":2.58,"error":null,"exit_code":0,"id":"paged-kv-waste","k'
    'ind":"component","last_stderr_line":null,"last_stdout_line":"paged_kv_report'
    "=886ac51944aacc8de3eff5d6d2714556ee073b985643cc56cb231ac2841b1814 config=day"
    "-86-paged-kv examples=6 example_steps=79 runs=4 verified_sequences=1216/1216"
    " preemptions=532 waste_rows=16 model=declared measured=false vllm=false page"
    'd_attention_kernel=false gpu=false cuda=false timed=false","ran":true,"reaso'
    'n":null,"seal":"886ac51944aacc8de3eff5d6d2714556ee073b985643cc56cb231ac2841b'
    '1814","status":"passed"},{"argv":["{venv}/bin/ai-journey-paged-kv","verify",'
    '"--report","{work}/paged-kv.json","--config","{source}/config/day-86-paged-k'
    'v.json"],"component":"day-86-paged-kv","elapsed_seconds":1.04,"error":null,"'
    'exit_code":0,"id":"paged-kv-verify","kind":"component","last_stderr_line":nu'
    'll,"last_stdout_line":"verified_paged_kv=886ac51944aacc8de3eff5d6d2714556ee0'
    "73b985643cc56cb231ac2841b1814 config=day-86-paged-kv examples=6 example_step"
    "s=79 runs=4 verified_sequences=1216/1216 preemptions=532 waste_rows=16 model"
    "=declared measured=false vllm=false paged_attention_kernel=false gpu=false c"
    'uda=false timed=false","ran":true,"reason":null,"seal":"886ac51944aacc8de3ef'
    'f5d6d2714556ee073b985643cc56cb231ac2841b1814","status":"passed"},{"argv":["{'
    'venv}/bin/ai-journey-prefix-cache","disaggregate","--config","{source}/confi'
    'g/day-87-prefix-cache.json","--output","{work}/prefix-cache.json"],"componen'
    't":"day-87-prefix-cache","elapsed_seconds":2.1,"error":null,"exit_code":0,"i'
    'd":"prefix-cache-disaggregate","kind":"component","last_stderr_line":null,"l'
    'ast_stdout_line":"prefix_cache_report=b1b9c10b51a54928d7dcb4dee41ce02ebbcc01'
    "a6103f996f966ded53781f7652 config=day-87-prefix-cache runs=18 cold_kv_matche"
    "s=18/18 cells=18 verdicts_disaggregate_linkbound_colocate nvlink=9/0/9 infin"
    'iband=7/2/9 simulated_on_cpu=true vllm=false gpu=false timed=false","ran":tr'
    'ue,"reason":null,"seal":"b1b9c10b51a54928d7dcb4dee41ce02ebbcc01a6103f996f966'
    'ded53781f7652","status":"passed"},{"argv":["{venv}/bin/ai-journey-prefix-cac'
    'he","verify","--report","{work}/prefix-cache.json","--config","{source}/conf'
    'ig/day-87-prefix-cache.json"],"component":"day-87-prefix-cache","elapsed_sec'
    'onds":0.85,"error":null,"exit_code":0,"id":"prefix-cache-verify","kind":"com'
    'ponent","last_stderr_line":null,"last_stdout_line":"verified_prefix_cache=b1'
    "b9c10b51a54928d7dcb4dee41ce02ebbcc01a6103f996f966ded53781f7652 config=day-87"
    "-prefix-cache runs=18 cold_kv_matches=18/18 cells=18 verdicts_disaggregate_l"
    "inkbound_colocate nvlink=9/0/9 infiniband=7/2/9 simulated_on_cpu=true vllm=f"
    'alse gpu=false timed=false","ran":true,"reason":null,"seal":"b1b9c10b51a5492'
    '8d7dcb4dee41ce02ebbcc01a6103f996f966ded53781f7652","status":"passed"},{"argv'
    '":["{venv}/bin/ai-journey-spec-theory","cost","--config","{source}/config/da'
    'y-88-spec-theory.json","--output","{work}/spec-theory.json"],"component":"da'
    'y-88-spec-theory","elapsed_seconds":1.27,"error":null,"exit_code":0,"id":"sp'
    'ec-theory-cost","kind":"component","last_stderr_line":null,"last_stdout_line'
    '":"spec_theory_report=33107336763433169a254141b2bfe883f4739538961c2eb1e6cc7e'
    "2069e49f43 config=day-88-spec-theory gain_cells=54 table_4_point=9/12 table_"
    "4_range=12/12 simulation_cells=27 sampling_cases=8 cost_rows=32 boundary mod"
    "el=declared measured=false vllm=false gpu=false draft_model_run=false timed="
    'false","ran":true,"reason":null,"seal":"33107336763433169a254141b2bfe883f473'
    '9538961c2eb1e6cc7e2069e49f43","status":"passed"},{"argv":["{venv}/bin/ai-jou'
    'rney-spec-theory","verify","--report","{work}/spec-theory.json","--config","'
    '{source}/config/day-88-spec-theory.json"],"component":"day-88-spec-theory","'
    'elapsed_seconds":0.59,"error":null,"exit_code":0,"id":"spec-theory-verify","'
    'kind":"component","last_stderr_line":null,"last_stdout_line":"verified_spec_'
    "theory=33107336763433169a254141b2bfe883f4739538961c2eb1e6cc7e2069e49f43 conf"
    "ig=day-88-spec-theory gain_cells=54 table_4_point=9/12 table_4_range=12/12 s"
    "imulation_cells=27 sampling_cases=8 cost_rows=32 boundary model=declared mea"
    'sured=false vllm=false gpu=false draft_model_run=false timed=false","ran":tr'
    'ue,"reason":null,"seal":"33107336763433169a254141b2bfe883f4739538961c2eb1e6c'
    'c7e2069e49f43","status":"passed"},{"argv":["{venv}/bin/ai-journey-radix-cach'
    'e","schedule","--config","{source}/config/day-89-radix-cache.json","--output'
    '","{work}/radix-cache.json"],"component":"day-89-radix-cache","elapsed_secon'
    'ds":9.42,"error":null,"exit_code":0,"id":"radix-cache-schedule","kind":"comp'
    'onent","last_stderr_line":null,"last_stdout_line":"radix_cache_report=479c37'
    "aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374 config=day-89-rad"
    "ix-cache compare_runs=36 cold_kv_matches=36/36 schedule_runs=36 theorem_lspf"
    "_bound=true cold_wait_fcfs=4,4,4,4 cold_wait_lspf=8,16,32,64 simulated_on_cp"
    'u=true sglang=false vllm=false gpu=false timed=false","ran":true,"reason":nu'
    'll,"seal":"479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374"'
    ',"status":"passed"},{"argv":["{venv}/bin/ai-journey-radix-cache","verify","-'
    '-report","{work}/radix-cache.json","--config","{source}/config/day-89-radix-'
    'cache.json"],"component":"day-89-radix-cache","elapsed_seconds":4.15,"error"'
    ':null,"exit_code":0,"id":"radix-cache-verify","kind":"component","last_stder'
    'r_line":null,"last_stdout_line":"verified_radix_cache=479c37aa97386bab2b58c4'
    "f54ac7422005e3a913c56ec36203a57fab336f0374 config=day-89-radix-cache compare"
    "_runs=36 cold_kv_matches=36/36 schedule_runs=36 theorem_lspf_bound=true cold"
    "_wait_fcfs=4,4,4,4 cold_wait_lspf=8,16,32,64 simulated_on_cpu=true sglang=fa"
    'lse vllm=false gpu=false timed=false","ran":true,"reason":null,"seal":"479c3'
    '7aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374","status":"passe'
    'd"},{"argv":["{venv}/bin/ai-journey-serve-load","verify","--report","{source'
    '}/config/day-90-recorded-serve-load-report.json","--config","{source}/config'
    '/day-90-recorded-serve-load-config.json"],"component":"day-87-serve-load","e'
    'lapsed_seconds":0.7,"error":null,"exit_code":0,"id":"serve-load-verify-recor'
    'ded","kind":"component","last_stderr_line":null,"last_stdout_line":"verified'
    "_serve_load_measurement=3df3156ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a"
    "9e8cd689c667 devices=cpu,mps skipped=none timed_passes=18 checked_passes=24 "
    "mismatched_passes=0 scope=local_engine_this_host load_before=5.45,4.43,4.19 "
    "load_after=5.45,4.43,4.19 vllm=false cuda=false nvidia_gpu=false cloud_insta"
    'nce=false","ran":true,"reason":null,"seal":"3df3156ebbf3ab7ea29ad07435aafa42'
    'ac2de2036fb594854d0a9e8cd689c667","status":"passed"},{"argv":["{venv}/bin/ai'
    '-journey-spec-decode","verify","--report","{source}/config/day-90-recorded-s'
    'pec-decode-report.json","--config","{source}/config/day-90-recorded-spec-dec'
    'ode-config.json"],"component":"day-88-spec-decode","elapsed_seconds":0.67,"e'
    'rror":null,"exit_code":0,"id":"spec-decode-verify-recorded","kind":"componen'
    't","last_stderr_line":null,"last_stdout_line":"verified_spec_decode_measurem'
    "ent=9af977348a2539490e2cf2ea141d30c02e3df217e89c0bc8f3f7c5bd3763d93f devices"
    "=cpu,mps skipped=none timed_passes=30 checked_passes=40 mismatched_passes=0 "
    "scope=local_engine_this_host load_before=3.51,3.29,3.10 load_after=3.39,3.27"
    ',3.09 vllm=false cuda=false nvidia_gpu=false trained_model=false","ran":true'
    ',"reason":null,"seal":"9af977348a2539490e2cf2ea141d30c02e3df217e89c0bc8f3f7c'
    '5bd3763d93f","status":"passed"},{"argv":["{venv}/bin/ai-journey-radix-serve"'
    ',"verify","--report","{source}/config/day-90-recorded-radix-serve-report.jso'
    'n","--config","{source}/config/day-90-recorded-radix-serve-config.json"],"co'
    'mponent":"day-89-radix-serve","elapsed_seconds":0.77,"error":null,"exit_code'
    '":0,"id":"radix-serve-verify-recorded","kind":"component","last_stderr_line"'
    ':null,"last_stdout_line":"verified_radix_serve_measurement=7b8c30fc0754be6bf'
    "ac9a7d93d60170962b6b438b5696954db87336d68d2b4ea devices=cpu,mps skipped=none"
    " timed_passes=72 checked_passes=96 checked_sequences=384 mismatched_sequence"
    "s=0 scope=local_engine_this_host load_before=3.97,4.99,4.33 load_after=4.13,"
    "5.01,4.34 sglang=false vllm=false cuda=false nvidia_gpu=false cloud_instance"
    '=false","ran":true,"reason":null,"seal":"7b8c30fc0754be6bfac9a7d93d60170962b'
    '6b438b5696954db87336d68d2b4ea","status":"passed"},{"argv":["{venv}/bin/ai-jo'
    'urney-metal-paged","verify","--report","{source}/config/day-90-recorded-meta'
    'l-paged-report.json","--config","{source}/config/day-90-recorded-metal-paged'
    '-config.json"],"component":"day-86-metal-paged","elapsed_seconds":0.86,"erro'
    'r":null,"exit_code":0,"id":"metal-paged-verify-recorded","kind":"component",'
    '"last_stderr_line":null,"last_stdout_line":"verified_metal_paged_measurement'
    "=870913aee97bb39bfd1c027f1eb26d3b34544861127e0aa6e234260d29dc7fb1 correctnes"
    "s_cases=2 benchmark_points=2 max_bound_ratio=3.422e-03 sentinel_rows=27408 h"
    "ypotheses_held=5/7 plan=78d19e67d8a7 bandwidth=105.37 scope=apple_gpu_metal_"
    "this_host load_before=10.49,13.58,13.80 load_after=10.49,13.58,13.80 cuda=fa"
    'lse nvidia=false vllm=false serving=false","ran":true,"reason":null,"seal":"'
    '870913aee97bb39bfd1c027f1eb26d3b34544861127e0aa6e234260d29dc7fb1","status":"'
    'passed"},{"argv":["{venv}/bin/ai-journey-serving-recovery","run","--source",'
    '"{source}/data/day-19-demo-names.txt","--config","{source}/config/day-70-ser'
    'ving-recovery.json","--run-dir","{work}/serving"],"component":"day-70-servin'
    'g-recovery","elapsed_seconds":1.29,"error":null,"exit_code":0,"id":"serving-'
    'recovery-run","kind":"component","last_stderr_line":null,"last_stdout_line":'
    '"{\\"duplicate_executions\\":0,\\"recovered\\":true,\\"report_sha256\\":\\"59548636'
    'def76d9152a145fa53a6be0bbba546b4b4f2c90841840c3c0a16ee8b\\",\\"requests\\":48,\\'
    '"run_id\\":\\"day-70-serving-recovery-c5c20a75744245aa\\",\\"summary_ms\\":{\\"det'
    'ection_latency_ms\\":5.427,\\"restart_latency_ms\\":111.907,\\"time_to_slo_recov'
    'ery_ms\\":183.908,\\"unavailability_ms\\":179.095},\\"verified\\":true}","ran":tr'
    'ue,"reason":null,"seal":"59548636def76d9152a145fa53a6be0bbba546b4b4f2c908418'
    '40c3c0a16ee8b","status":"passed"},{"argv":["{venv}/bin/ai-journey-serving-re'
    'covery","verify","--run-dir","{work}/serving"],"component":"day-70-serving-r'
    'ecovery","elapsed_seconds":0.08,"error":null,"exit_code":0,"id":"serving-rec'
    'overy-verify","kind":"component","last_stderr_line":null,"last_stdout_line":'
    '"{\\"duplicate_executions\\":0,\\"recovered\\":true,\\"report_sha256\\":\\"59548636'
    'def76d9152a145fa53a6be0bbba546b4b4f2c90841840c3c0a16ee8b\\",\\"requests\\":48,\\'
    '"run_id\\":\\"day-70-serving-recovery-c5c20a75744245aa\\",\\"summary_ms\\":{\\"det'
    'ection_latency_ms\\":5.427,\\"restart_latency_ms\\":111.907,\\"time_to_slo_recov'
    'ery_ms\\":183.908,\\"unavailability_ms\\":179.095},\\"verified\\":true}","ran":tr'
    'ue,"reason":null,"seal":"59548636def76d9152a145fa53a6be0bbba546b4b4f2c908418'
    '40c3c0a16ee8b","status":"passed"},{"argv":["{venv}/bin/ai-journey-recovery",'
    '"run","--source","{source}/data/day-19-demo-names.txt","--config","{source}/'
    'config/day-70-worker-recovery.json","--run-dir","{work}/worker"],"component"'
    ':"day-70-worker-recovery","elapsed_seconds":0.73,"error":null,"exit_code":0,'
    '"id":"worker-recovery-run","kind":"component","last_stderr_line":null,"last_'
    'stdout_line":"{\\"attempts\\":{\\"failed_attempt_id\\":\\"attempt-1-fa2ef73f37796'
    'af1\\",\\"failed_exit_code\\":-9,\\"parent_checkpoint_sha256\\":\\"e7338a7a0c555a2'
    'd3c53cd9c23575ba4ce42bfc8c49c274ccae5533e7a7b06bf\\",\\"resumed_attempt_id\\":\\'
    '"attempt-2-7ef333dd82265020\\",\\"resumed_exit_code\\":0},\\"evidence_boundary\\"'
    ':\\"Measured local CPU process-kill recovery on one host. This does not prove'
    " NVIDIA GPU, distributed, serving, production, model-quality, cost, or learn"
    'er-completion evidence.\\",\\"experiment\\":{\\"config_sha256\\":\\"0583d91d674bfb'
    'd744ae56f828fd3aeae70c9f307e0c08c38dd4f45feaf3ab38\\",\\"run_id\\":\\"day-70-wor'
    'ker-recovery-0583d91d674bfbd7\\",\\"source_bytes\\":120,\\"source_sha256\\":\\"f36'
    '70d269756a7b8800389c29599c25b2eccc63ca16e7b4f84b532d21f973411\\",\\"work_items'
    '\\":20,\\"workload_sha256\\":\\"74614a82b657487bd933b5cb15c3302d92a0dccddc6886df'
    '52a29279cee5c4b2\\"},\\"fault\\":{\\"checkpoint_interval\\":4,\\"fault_after_items'
    '\\":11,\\"mechanism\\":\\"process_kill\\"},\\"loss_assessment\\":{\\"duplicated_comm'
    'itted_items\\":0,\\"durable_items_at_fault\\":8,\\"fault_observed_items\\":11,\\"f'
    'inal_items\\":20,\\"lost_uncheckpointed_items\\":3,\\"omitted_items\\":0,\\"replay'
    'ed_items\\":3},\\"report_sha256\\":\\"271fa91aeae987718757508fc7445a60581280cd48'
    'a1ae5020007a0432770ed5\\",\\"schema_version\\":1,\\"timing\\":{\\"detection_time_m'
    's\\":9.720167,\\"failure_detected_ns\\":337277117452250,\\"fault_injected_ns\\":3'
    '37277107732083,\\"recovery_completed_ns\\":337277187809500,\\"recovery_time_ms\\'
    '":80.077417,\\"restart_delay_ms\\":7.984166,\\"restart_started_ns\\":33727712543'
    '6416},\\"trace_sha256\\":\\"6ead5ec1f7d64e922c967cab9a98c3dd8f1a6e09e626be23d07'
    'd09a045545dc6\\"}","ran":true,"reason":null,"seal":"271fa91aeae987718757508fc'
    '7445a60581280cd48a1ae5020007a0432770ed5","status":"passed"},{"argv":["{venv}'
    '/bin/ai-journey-recovery","verify","--run-dir","{work}/worker"],"component":'
    '"day-70-worker-recovery","elapsed_seconds":0.06,"error":null,"exit_code":0,"'
    'id":"worker-recovery-verify","kind":"component","last_stderr_line":null,"las'
    't_stdout_line":"{\\"attempts\\":{\\"failed_attempt_id\\":\\"attempt-1-fa2ef73f377'
    '96af1\\",\\"failed_exit_code\\":-9,\\"parent_checkpoint_sha256\\":\\"e7338a7a0c555'
    'a2d3c53cd9c23575ba4ce42bfc8c49c274ccae5533e7a7b06bf\\",\\"resumed_attempt_id\\"'
    ':\\"attempt-2-7ef333dd82265020\\",\\"resumed_exit_code\\":0},\\"evidence_boundary'
    '\\":\\"Measured local CPU process-kill recovery on one host. This does not pro'
    "ve NVIDIA GPU, distributed, serving, production, model-quality, cost, or lea"
    'rner-completion evidence.\\",\\"experiment\\":{\\"config_sha256\\":\\"0583d91d674b'
    'fbd744ae56f828fd3aeae70c9f307e0c08c38dd4f45feaf3ab38\\",\\"run_id\\":\\"day-70-w'
    'orker-recovery-0583d91d674bfbd7\\",\\"source_bytes\\":120,\\"source_sha256\\":\\"f'
    '3670d269756a7b8800389c29599c25b2eccc63ca16e7b4f84b532d21f973411\\",\\"work_ite'
    'ms\\":20,\\"workload_sha256\\":\\"74614a82b657487bd933b5cb15c3302d92a0dccddc6886'
    'df52a29279cee5c4b2\\"},\\"fault\\":{\\"checkpoint_interval\\":4,\\"fault_after_ite'
    'ms\\":11,\\"mechanism\\":\\"process_kill\\"},\\"loss_assessment\\":{\\"duplicated_co'
    'mmitted_items\\":0,\\"durable_items_at_fault\\":8,\\"fault_observed_items\\":11,\\'
    '"final_items\\":20,\\"lost_uncheckpointed_items\\":3,\\"omitted_items\\":0,\\"repl'
    'ayed_items\\":3},\\"report_sha256\\":\\"271fa91aeae987718757508fc7445a60581280cd'
    '48a1ae5020007a0432770ed5\\",\\"schema_version\\":1,\\"timing\\":{\\"detection_time'
    '_ms\\":9.720167,\\"failure_detected_ns\\":337277117452250,\\"fault_injected_ns\\"'
    ':337277107732083,\\"recovery_completed_ns\\":337277187809500,\\"recovery_time_m'
    's\\":80.077417,\\"restart_delay_ms\\":7.984166,\\"restart_started_ns\\":337277125'
    '436416},\\"trace_sha256\\":\\"6ead5ec1f7d64e922c967cab9a98c3dd8f1a6e09e626be23d'
    '07d09a045545dc6\\"}","ran":true,"reason":null,"seal":"271fa91aeae987718757508'
    'fc7445a60581280cd48a1ae5020007a0432770ed5","status":"passed"},{"argv":["{ven'
    'v}/bin/ai-journey-telemetry-metrics","export","--config","{source}/config/da'
    'y-73-telemetry-metrics.json","--serving-run-dir","{work}/serving","--worker-'
    'run-dir","{work}/worker","--output-dir","{work}/metrics"],"component":"day-7'
    '3-telemetry","elapsed_seconds":0.72,"error":null,"exit_code":0,"id":"telemet'
    'ry-metrics-export","kind":"component","last_stderr_line":null,"last_stdout_l'
    'ine":"{\\"alerting_rules\\":11,\\"breached_objectives\\":[],\\"families\\":28,\\"fi'
    'ring_alerts\\":[],\\"recording_rules\\":3,\\"report_sha256\\":\\"9f55ec69bf4c4a71a'
    '32d133d62a865fc4bce68d39b4ea803aed51bfb5d3f03d2\\",\\"samples\\":171,\\"scope\\":'
    '\\"local_cpu_lab\\",\\"series\\":45,\\"verified\\":true}","ran":true,"reason":null'
    ',"seal":"9f55ec69bf4c4a71a32d133d62a865fc4bce68d39b4ea803aed51bfb5d3f03d2","'
    'status":"passed"},{"argv":["{venv}/bin/ai-journey-telemetry-metrics","verify'
    '","--output-dir","{work}/metrics","--serving-run-dir","{work}/serving","--wo'
    'rker-run-dir","{work}/worker","--config","{source}/config/day-73-telemetry-m'
    'etrics.json"],"component":"day-73-telemetry","elapsed_seconds":0.08,"error":'
    'null,"exit_code":0,"id":"telemetry-metrics-verify","kind":"component","last_'
    'stderr_line":null,"last_stdout_line":"{\\"alerting_rules\\":11,\\"breached_obje'
    'ctives\\":[],\\"families\\":28,\\"firing_alerts\\":[],\\"recording_rules\\":3,\\"rep'
    'ort_sha256\\":\\"9f55ec69bf4c4a71a32d133d62a865fc4bce68d39b4ea803aed51bfb5d3f0'
    '3d2\\",\\"samples\\":171,\\"scope\\":\\"local_cpu_lab\\",\\"series\\":45,\\"verified\\"'
    ':true}","ran":true,"reason":null,"seal":"9f55ec69bf4c4a71a32d133d62a865fc4bc'
    'e68d39b4ea803aed51bfb5d3f03d2","status":"passed"},{"argv":["{venv}/bin/ai-jo'
    'urney-telemetry-traces","export","--config","{source}/config/day-73-telemetr'
    'y-traces.json","--serving-run-dir","{work}/serving","--worker-run-dir","{wor'
    'k}/worker","--output-dir","{work}/traces"],"component":"day-73-telemetry","e'
    'lapsed_seconds":0.76,"error":null,"exit_code":0,"id":"telemetry-traces-expor'
    't","kind":"component","last_stderr_line":null,"last_stdout_line":"{\\"export_'
    'sha256\\":\\"c9cfe648d8ae8fc1cf84a95f9ba47e9e381da4d7ca4e74ed0243e23d4c2ccced\\'
    '",\\"kind\\":\\"ai-journey-telemetry-trace-export\\",\\"report_sha256\\":\\"749b54e'
    '4e7a827de6805d40579f1501317438e15bcc4f2e95bea975b006bcb30\\",\\"spans\\":117,\\"'
    'telemetry_scope\\":\\"local-cpu-lab\\",\\"traces\\":[{\\"lab\\":\\"serving-recovery\\'
    '",\\"run_id\\":\\"day-70-serving-recovery-c5c20a75744245aa\\",\\"traceparent\\":\\"'
    '00-cfae042713b18ef4b9b1bc57ab9f469e-1f6f327a698f4850-01\\"},{\\"lab\\":\\"worker'
    '-recovery\\",\\"run_id\\":\\"day-70-worker-recovery-0583d91d674bfbd7\\",\\"tracepa'
    'rent\\":\\"00-3c5a9caa9dffa57de239802a61b1c163-0b85c54d4f968ec7-01\\"}],\\"verif'
    'ied\\":true}","ran":true,"reason":null,"seal":"749b54e4e7a827de6805d40579f150'
    '1317438e15bcc4f2e95bea975b006bcb30","status":"passed"},{"argv":["{venv}/bin/'
    'ai-journey-telemetry-traces","verify","--report","{work}/traces/report.json"'
    ',"--serving-run-dir","{work}/serving","--worker-run-dir","{work}/worker","--'
    'config","{source}/config/day-73-telemetry-traces.json"],"component":"day-73-'
    'telemetry","elapsed_seconds":0.09,"error":null,"exit_code":0,"id":"telemetry'
    '-traces-verify","kind":"component","last_stderr_line":null,"last_stdout_line'
    '":"{\\"export_sha256\\":\\"c9cfe648d8ae8fc1cf84a95f9ba47e9e381da4d7ca4e74ed0243'
    'e23d4c2ccced\\",\\"kind\\":\\"ai-journey-telemetry-trace-export\\",\\"report_sha25'
    '6\\":\\"749b54e4e7a827de6805d40579f1501317438e15bcc4f2e95bea975b006bcb30\\",\\"s'
    'pans\\":117,\\"telemetry_scope\\":\\"local-cpu-lab\\",\\"traces\\":[{\\"lab\\":\\"serv'
    'ing-recovery\\",\\"run_id\\":\\"day-70-serving-recovery-c5c20a75744245aa\\",\\"tra'
    'ceparent\\":\\"00-cfae042713b18ef4b9b1bc57ab9f469e-1f6f327a698f4850-01\\"},{\\"l'
    'ab\\":\\"worker-recovery\\",\\"run_id\\":\\"day-70-worker-recovery-0583d91d674bfbd'
    '7\\",\\"traceparent\\":\\"00-3c5a9caa9dffa57de239802a61b1c163-0b85c54d4f968ec7-0'
    '1\\"}],\\"verified\\":true}","ran":true,"reason":null,"seal":"749b54e4e7a827de6'
    '805d40579f1501317438e15bcc4f2e95bea975b006bcb30","status":"passed"},{"argv":'
    '["{venv}/bin/ai-journey-telemetry-traces","dashboard","--config","{source}/c'
    'onfig/day-73-telemetry-traces.json","--output-dir","{work}/dashboard"],"comp'
    'onent":"day-73-telemetry","elapsed_seconds":0.08,"error":null,"exit_code":0,'
    '"id":"telemetry-dashboard","kind":"component","last_stderr_line":null,"last_'
    'stdout_line":"{\\"dashboard_sha256\\":\\"c2e89b674eb002ad0540f081bcfc190c22d514'
    'ca80ebfdc8c3f0491e5b7b2013\\",\\"kind\\":\\"ai-journey-telemetry-dashboard\\",\\"p'
    'anels\\":7,\\"report_sha256\\":\\"6ebb4c79439df3aa0dbfb95cad6fa02f7e853dd6a899fc'
    'c9929c402c22a69acd\\",\\"schema_version\\":39,\\"targets\\":12,\\"telemetry_scope\\'
    '":\\"local-cpu-lab\\",\\"uid\\":\\"ai-journey-day-73-recovery\\",\\"verified\\":true'
    '}","ran":true,"reason":null,"seal":"6ebb4c79439df3aa0dbfb95cad6fa02f7e853dd6'
    'a899fcc9929c402c22a69acd","status":"passed"},{"argv":["{venv}/bin/ai-journey'
    '-telemetry-traces","verify","--report","{work}/dashboard/report.json","--con'
    'fig","{source}/config/day-73-telemetry-traces.json"],"component":"day-73-tel'
    'emetry","elapsed_seconds":0.07,"error":null,"exit_code":0,"id":"telemetry-da'
    'shboard-verify","kind":"component","last_stderr_line":null,"last_stdout_line'
    '":"{\\"dashboard_sha256\\":\\"c2e89b674eb002ad0540f081bcfc190c22d514ca80ebfdc8c'
    '3f0491e5b7b2013\\",\\"kind\\":\\"ai-journey-telemetry-dashboard\\",\\"panels\\":7,\\'
    '"report_sha256\\":\\"6ebb4c79439df3aa0dbfb95cad6fa02f7e853dd6a899fcc9929c402c2'
    '2a69acd\\",\\"schema_version\\":39,\\"targets\\":12,\\"telemetry_scope\\":\\"local-c'
    'pu-lab\\",\\"uid\\":\\"ai-journey-day-73-recovery\\",\\"verified\\":true}","ran":tr'
    'ue,"reason":null,"seal":"6ebb4c79439df3aa0dbfb95cad6fa02f7e853dd6a899fcc9929'
    'c402c22a69acd","status":"passed"}],"summary":{"failed":0,"isolated":true,"pa'
    'ssed":29,"passed_all":true,"pinned_seals":14,"pinned_seals_matched":14,"skip'
    'ped":0,"steps":29,"torch_found":false},"wheel":{"bytes":2950334,"file":"ajay'
    '_ai_journey-0.1.0-py3-none-any.whl","sha256":"2ea646c7c7a7fd97b1c52af7d15eca'
    '17076049e5ffbe9a97710c54c7bb48ad4d","source_date_epoch":1796631216}}'
)

# The canonical report of the second audit of the same commit, byte for
# byte, without its final newline.
SECOND_AUDIT_JSON = (
    '{"audit_python":{"build_version":"1.2.2.post1","implementation":"CPython","in_'
    'virtual_environment":true,"setuptools_version":"84.2.1","version":"3.11.14"},"'
    'commit":{"commit":"bcbe8a37257350c6899e609f219d6f4ad53b1398","commit_time":179'
    '6631216,"dirty":false,"dirty_entries":0,"tree":"a4706edabb0c058ffbfddf41c54af8'
    'b585c8c94d"},"config":{"mapping":{"name":"day-90-platform-release","numpy":{"i'
    'ndex_url":"https://pypi.org/simple","requirement":"numpy>=1.24,<2"},"schema_ve'
    'rsion":1,"statement":"A clean-environment reproduction audit of the inference '
    "platform labs of this repository. The audit exports the commit, builds its whe"
    "el, makes a new virtual environment with the wheel and numpy only, and runs ea"
    "ch step with the installed console scripts from a directory outside the reposi"
    'tory. No step needs torch, a GPU, vLLM, SGLang or a network.","steps":[{"after'
    '":[],"args":["waste","--config","{source}/config/day-86-paged-kv.json","--outp'
    'ut","{work}/paged-kv.json"],"command":"ai-journey-paged-kv","component":"day-8'
    '6-paged-kv","fields":null,"id":"paged-kv-waste","same_seal_as":null,"seal":"88'
    '6ac51944aacc8de3eff5d6d2714556ee073b985643cc56cb231ac2841b1814"},{"after":["pa'
    'ged-kv-waste"],"args":["verify","--report","{work}/paged-kv.json","--config","'
    '{source}/config/day-86-paged-kv.json"],"command":"ai-journey-paged-kv","compon'
    'ent":"day-86-paged-kv","fields":null,"id":"paged-kv-verify","same_seal_as":nul'
    'l,"seal":"886ac51944aacc8de3eff5d6d2714556ee073b985643cc56cb231ac2841b1814"},{'
    '"after":[],"args":["disaggregate","--config","{source}/config/day-87-prefix-ca'
    'che.json","--output","{work}/prefix-cache.json"],"command":"ai-journey-prefix-'
    'cache","component":"day-87-prefix-cache","fields":null,"id":"prefix-cache-disa'
    'ggregate","same_seal_as":null,"seal":"b1b9c10b51a54928d7dcb4dee41ce02ebbcc01a6'
    '103f996f966ded53781f7652"},{"after":["prefix-cache-disaggregate"],"args":["ver'
    'ify","--report","{work}/prefix-cache.json","--config","{source}/config/day-87-'
    'prefix-cache.json"],"command":"ai-journey-prefix-cache","component":"day-87-pr'
    'efix-cache","fields":null,"id":"prefix-cache-verify","same_seal_as":null,"seal'
    '":"b1b9c10b51a54928d7dcb4dee41ce02ebbcc01a6103f996f966ded53781f7652"},{"after"'
    ':[],"args":["cost","--config","{source}/config/day-88-spec-theory.json","--out'
    'put","{work}/spec-theory.json"],"command":"ai-journey-spec-theory","component"'
    ':"day-88-spec-theory","fields":null,"id":"spec-theory-cost","same_seal_as":nul'
    'l,"seal":"33107336763433169a254141b2bfe883f4739538961c2eb1e6cc7e2069e49f43"},{'
    '"after":["spec-theory-cost"],"args":["verify","--report","{work}/spec-theory.j'
    'son","--config","{source}/config/day-88-spec-theory.json"],"command":"ai-journ'
    'ey-spec-theory","component":"day-88-spec-theory","fields":null,"id":"spec-theo'
    'ry-verify","same_seal_as":null,"seal":"33107336763433169a254141b2bfe883f473953'
    '8961c2eb1e6cc7e2069e49f43"},{"after":[],"args":["schedule","--config","{source'
    '}/config/day-89-radix-cache.json","--output","{work}/radix-cache.json"],"comma'
    'nd":"ai-journey-radix-cache","component":"day-89-radix-cache","fields":null,"i'
    'd":"radix-cache-schedule","same_seal_as":null,"seal":"479c37aa97386bab2b58c4f5'
    '4ac7422005e3a913c56ec36203a57fab336f0374"},{"after":["radix-cache-schedule"],"'
    'args":["verify","--report","{work}/radix-cache.json","--config","{source}/conf'
    'ig/day-89-radix-cache.json"],"command":"ai-journey-radix-cache","component":"d'
    'ay-89-radix-cache","fields":null,"id":"radix-cache-verify","same_seal_as":null'
    ',"seal":"479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374"},{"'
    'after":[],"args":["verify","--report","{source}/config/day-90-recorded-serve-l'
    'oad-report.json","--config","{source}/config/day-90-recorded-serve-load-config'
    '.json"],"command":"ai-journey-serve-load","component":"day-87-serve-load","fie'
    'lds":null,"id":"serve-load-verify-recorded","same_seal_as":null,"seal":"3df315'
    '6ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a9e8cd689c667"},{"after":[],"args'
    '":["verify","--report","{source}/config/day-90-recorded-spec-decode-report.jso'
    'n","--config","{source}/config/day-90-recorded-spec-decode-config.json"],"comm'
    'and":"ai-journey-spec-decode","component":"day-88-spec-decode","fields":null,"'
    'id":"spec-decode-verify-recorded","same_seal_as":null,"seal":"9af977348a253949'
    '0e2cf2ea141d30c02e3df217e89c0bc8f3f7c5bd3763d93f"},{"after":[],"args":["verify'
    '","--report","{source}/config/day-90-recorded-radix-serve-report.json","--conf'
    'ig","{source}/config/day-90-recorded-radix-serve-config.json"],"command":"ai-j'
    'ourney-radix-serve","component":"day-89-radix-serve","fields":null,"id":"radix'
    '-serve-verify-recorded","same_seal_as":null,"seal":"7b8c30fc0754be6bfac9a7d93d'
    '60170962b6b438b5696954db87336d68d2b4ea"},{"after":[],"args":["verify","--repor'
    't","{source}/config/day-90-recorded-metal-paged-report.json","--config","{sour'
    'ce}/config/day-90-recorded-metal-paged-config.json"],"command":"ai-journey-met'
    'al-paged","component":"day-86-metal-paged","fields":null,"id":"metal-paged-ver'
    'ify-recorded","same_seal_as":null,"seal":"870913aee97bb39bfd1c027f1eb26d3b3454'
    '4861127e0aa6e234260d29dc7fb1"},{"after":[],"args":["run","--source","{source}/'
    'data/day-19-demo-names.txt","--config","{source}/config/day-70-serving-recover'
    'y.json","--run-dir","{work}/serving"],"command":"ai-journey-serving-recovery",'
    '"component":"day-70-serving-recovery","fields":{"duplicate_executions":0,"reco'
    'vered":true,"requests":48,"verified":true},"id":"serving-recovery-run","same_s'
    'eal_as":null,"seal":null},{"after":["serving-recovery-run"],"args":["verify","'
    '--run-dir","{work}/serving"],"command":"ai-journey-serving-recovery","componen'
    't":"day-70-serving-recovery","fields":{"recovered":true,"verified":true},"id":'
    '"serving-recovery-verify","same_seal_as":"serving-recovery-run","seal":null},{'
    '"after":[],"args":["run","--source","{source}/data/day-19-demo-names.txt","--c'
    'onfig","{source}/config/day-70-worker-recovery.json","--run-dir","{work}/worke'
    'r"],"command":"ai-journey-recovery","component":"day-70-worker-recovery","fiel'
    'ds":{"loss_assessment.duplicated_committed_items":0,"loss_assessment.final_ite'
    'ms":20,"loss_assessment.omitted_items":0},"id":"worker-recovery-run","same_sea'
    'l_as":null,"seal":null},{"after":["worker-recovery-run"],"args":["verify","--r'
    'un-dir","{work}/worker"],"command":"ai-journey-recovery","component":"day-70-w'
    'orker-recovery","fields":{"loss_assessment.omitted_items":0},"id":"worker-reco'
    'very-verify","same_seal_as":"worker-recovery-run","seal":null},{"after":["serv'
    'ing-recovery-verify","worker-recovery-verify"],"args":["export","--config","{s'
    'ource}/config/day-73-telemetry-metrics.json","--serving-run-dir","{work}/servi'
    'ng","--worker-run-dir","{work}/worker","--output-dir","{work}/metrics"],"comma'
    'nd":"ai-journey-telemetry-metrics","component":"day-73-telemetry","fields":{"f'
    'amilies":28,"verified":true},"id":"telemetry-metrics-export","same_seal_as":nu'
    'll,"seal":null},{"after":["telemetry-metrics-export"],"args":["verify","--outp'
    'ut-dir","{work}/metrics","--serving-run-dir","{work}/serving","--worker-run-di'
    'r","{work}/worker","--config","{source}/config/day-73-telemetry-metrics.json"]'
    ',"command":"ai-journey-telemetry-metrics","component":"day-73-telemetry","fiel'
    'ds":{"verified":true},"id":"telemetry-metrics-verify","same_seal_as":"telemetr'
    'y-metrics-export","seal":null},{"after":["serving-recovery-verify","worker-rec'
    'overy-verify"],"args":["export","--config","{source}/config/day-73-telemetry-t'
    'races.json","--serving-run-dir","{work}/serving","--worker-run-dir","{work}/wo'
    'rker","--output-dir","{work}/traces"],"command":"ai-journey-telemetry-traces",'
    '"component":"day-73-telemetry","fields":{"verified":true},"id":"telemetry-trac'
    'es-export","same_seal_as":null,"seal":null},{"after":["telemetry-traces-export'
    '"],"args":["verify","--report","{work}/traces/report.json","--serving-run-dir"'
    ',"{work}/serving","--worker-run-dir","{work}/worker","--config","{source}/conf'
    'ig/day-73-telemetry-traces.json"],"command":"ai-journey-telemetry-traces","com'
    'ponent":"day-73-telemetry","fields":{"verified":true},"id":"telemetry-traces-v'
    'erify","same_seal_as":"telemetry-traces-export","seal":null},{"after":[],"args'
    '":["dashboard","--config","{source}/config/day-73-telemetry-traces.json","--ou'
    'tput-dir","{work}/dashboard"],"command":"ai-journey-telemetry-traces","compone'
    'nt":"day-73-telemetry","fields":{"panels":7,"verified":true},"id":"telemetry-d'
    'ashboard","same_seal_as":null,"seal":"6ebb4c79439df3aa0dbfb95cad6fa02f7e853dd6'
    'a899fcc9929c402c22a69acd"},{"after":["telemetry-dashboard"],"args":["verify","'
    '--report","{work}/dashboard/report.json","--config","{source}/config/day-73-te'
    'lemetry-traces.json"],"command":"ai-journey-telemetry-traces","component":"day'
    '-73-telemetry","fields":{"verified":true},"id":"telemetry-dashboard-verify","s'
    'ame_seal_as":"telemetry-dashboard","seal":"6ebb4c79439df3aa0dbfb95cad6fa02f7e8'
    '53dd6a899fcc9929c402c22a69acd"}]},"name":"day-90-platform-release","sha256":"6'
    '718b63f316a297cd3fbe7b396cd8b7ba8417c2062b91b947de88da038558ba0"},"environment'
    '":{"ai_journey_file":"lib/python3.11/site-packages/ai_journey/__init__.py","ai'
    '_journey_in_prefix":true,"executable_in_prefix":true,"numpy_in_prefix":true,"n'
    'umpy_version":"1.26.4","path_entries_in_other_site_packages":0,"path_entries_i'
    'n_repository":0,"prefix_differs_from_base_prefix":true,"python_implementation"'
    ':"CPython","python_version":"3.11.14","torch_found":false,"user_site_enabled":'
    'false},"evidence_boundary":"One host ran this audit on one commit, with CPU co'
    "de paths only. The new environment held the wheel, numpy and the pip tools, an"
    "d no torch. The audit verified the recorded measured reports again, but it did"
    ' not measure them again.","finished_utc":"2026-12-07T19:07:03Z","host":{"cpu_c'
    'ount":11,"cpu_model":"Apple M3 Pro","cpu_model_source":"sysctl machdep.cpu.bra'
    'nd_string","machine":"arm64","memory_bytes":19327352832,"memory_source":"sysct'
    'l hw.memsize","platform":"macOS-27.2.1-arm64-arm-64bit","release":"27.2.0","sy'
    'stem":"Darwin"},"load_average_after":[7.96,5.68,4.55],"load_average_before":[4'
    '.01,4.77,4.18],"numpy_source":{"index_url":null,"kind":"find-links","requireme'
    'nt":"numpy>=1.24,<2","wheels":[{"bytes":13997127,"file":"numpy-1.26.4-cp311-cp'
    '311-macosx_11_0_arm64.whl","sha256":"edd8b5fe47dab091176d21bb6de568acdd906d188'
    '7a4584a15a9a96a1dca06ef"}]},"pip_freeze":["ajay-ai-journey @ file://{output}/d'
    "ist/ajay_ai_journey-0.1.0-py3-none-any.whl#sha256=2ea646c7c7a7fd97b1c52af7d15e"
    'ca17076049e5ffbe9a97710c54c7bb48ad4d","numpy==1.26.4","pip==24.0","setuptools='
    '=79.0.1"],"report":"day-90-platform-audit","report_sha256":"ca77df1c358f2a2968'
    '979aabaa5174d860adf0b5f2c0261674f265e42f8498bf","schema_version":1,"started_ut'
    'c":"2026-12-07T19:06:04Z","step_environment":{"HOME":"{output}/home","PATH":"{'
    'venv}/bin","TMPDIR":"{output}/tmp","cwd":"{work}","variables":["HOME","PATH","'
    'PIP_CONFIG_FILE","PYTHONUTF8","TMPDIR"]},"steps":[{"argv":["/usr/bin/git","-C"'
    ',"{repository}","archive","--format=tar","--output={output}/source.tar","HEAD"'
    '],"component":null,"elapsed_seconds":0.85,"error":null,"exit_code":0,"id":"sou'
    'rce-archive","kind":"setup","last_stderr_line":null,"last_stdout_line":null,"r'
    'an":true,"reason":null,"seal":null,"status":"passed"},{"argv":["{home}/.venvs/'
    'ai-journey-311/bin/python","-m","build","--wheel","--no-isolation","--outdir",'
    '"{output}/dist","{source}"],"component":null,"elapsed_seconds":9.85,"error":nu'
    'll,"exit_code":0,"id":"build-wheel","kind":"setup","last_stderr_line":null,"la'
    'st_stdout_line":"Successfully built ajay_ai_journey-0.1.0-py3-none-any.whl","r'
    'an":true,"reason":null,"seal":null,"status":"passed"},{"argv":["{home}/.venvs/'
    'ai-journey-311/bin/python","-m","venv","{venv}"],"component":null,"elapsed_sec'
    'onds":2.96,"error":null,"exit_code":0,"id":"create-venv","kind":"setup","last_'
    'stderr_line":null,"last_stdout_line":null,"ran":true,"reason":null,"seal":null'
    ',"status":"passed"},{"argv":["{venv}/bin/python","-m","pip","install","--no-de'
    'ps","--no-index","--no-cache-dir","--disable-pip-version-check","--no-input","'
    '{output}/dist/ajay_ai_journey-0.1.0-py3-none-any.whl"],"component":null,"elaps'
    'ed_seconds":2.87,"error":null,"exit_code":0,"id":"install-wheel","kind":"setup'
    '","last_stderr_line":null,"last_stdout_line":"Successfully installed ajay-ai-j'
    'ourney-0.1.0","ran":true,"reason":null,"seal":null,"status":"passed"},{"argv":'
    '["{venv}/bin/python","-m","pip","install","--no-cache-dir","--disable-pip-vers'
    'ion-check","--no-input","--only-binary=:all:","--no-index","--find-links","{wh'
    'eelhouse}","numpy>=1.24,<2"],"component":null,"elapsed_seconds":1.98,"error":n'
    'ull,"exit_code":0,"id":"install-numpy","kind":"setup","last_stderr_line":"ajay'
    '-ai-journey 0.1.0 requires torch<3,>=2.2, which is not installed.","last_stdou'
    't_line":"Successfully installed numpy-1.26.4","ran":true,"reason":null,"seal":'
    'null,"status":"passed"},{"argv":["{venv}/bin/python","{output}/isolation_probe'
    '.py","{repository}","{home}/.venvs/ai-journey-311/lib/python3.11/site-packages'
    '","{home}/.local/lib/python3.11/site-packages","{home}/.local/share/uv/python/'
    'cpython-3.11.14-macos-aarch64-none/lib/python3.11/site-packages"],"component":'
    'null,"elapsed_seconds":2.16,"error":null,"exit_code":0,"id":"probe-isolation",'
    '"kind":"setup","last_stderr_line":null,"last_stdout_line":"{\\"ai_journey_file'
    '\\": \\"lib/python3.11/site-packages/ai_journey/__init__.py\\", \\"ai_journey_'
    'in_prefix\\": true, \\"executable_in_prefix\\": true, \\"numpy_in_prefix\\": t'
    'rue, \\"numpy_version\\": \\"1.26.4\\", \\"path_entries_in_other_site_packages'
    '\\": 0, \\"path_entries_in_repository\\": 0, \\"prefix_differs_from_base_prefi'
    'x\\": true, \\"python_implementation\\": \\"CPython\\", \\"python_version\\": '
    '\\"3.11.14\\", \\"torch_found\\": false, \\"user_site_enabled\\": false}","ran'
    '":true,"reason":null,"seal":null,"status":"passed"},{"argv":["{venv}/bin/pytho'
    'n","-m","pip","freeze","--all","--disable-pip-version-check"],"component":null'
    ',"elapsed_seconds":0.34,"error":null,"exit_code":0,"id":"pip-freeze","kind":"s'
    'etup","last_stderr_line":null,"last_stdout_line":"setuptools==79.0.1","ran":tr'
    'ue,"reason":null,"seal":null,"status":"passed"},{"argv":["{venv}/bin/ai-journe'
    'y-paged-kv","waste","--config","{source}/config/day-86-paged-kv.json","--outpu'
    't","{work}/paged-kv.json"],"component":"day-86-paged-kv","elapsed_seconds":2.9'
    '3,"error":null,"exit_code":0,"id":"paged-kv-waste","kind":"component","last_st'
    'derr_line":null,"last_stdout_line":"paged_kv_report=886ac51944aacc8de3eff5d6d2'
    "714556ee073b985643cc56cb231ac2841b1814 config=day-86-paged-kv examples=6 examp"
    "le_steps=79 runs=4 verified_sequences=1216/1216 preemptions=532 waste_rows=16 "
    "model=declared measured=false vllm=false paged_attention_kernel=false gpu=fals"
    'e cuda=false timed=false","ran":true,"reason":null,"seal":"886ac51944aacc8de3e'
    'ff5d6d2714556ee073b985643cc56cb231ac2841b1814","status":"passed"},{"argv":["{v'
    'env}/bin/ai-journey-paged-kv","verify","--report","{work}/paged-kv.json","--co'
    'nfig","{source}/config/day-86-paged-kv.json"],"component":"day-86-paged-kv","e'
    'lapsed_seconds":1.49,"error":null,"exit_code":0,"id":"paged-kv-verify","kind":'
    '"component","last_stderr_line":null,"last_stdout_line":"verified_paged_kv=886a'
    "c51944aacc8de3eff5d6d2714556ee073b985643cc56cb231ac2841b1814 config=day-86-pag"
    "ed-kv examples=6 example_steps=79 runs=4 verified_sequences=1216/1216 preempti"
    "ons=532 waste_rows=16 model=declared measured=false vllm=false paged_attention"
    '_kernel=false gpu=false cuda=false timed=false","ran":true,"reason":null,"seal'
    '":"886ac51944aacc8de3eff5d6d2714556ee073b985643cc56cb231ac2841b1814","status":'
    '"passed"},{"argv":["{venv}/bin/ai-journey-prefix-cache","disaggregate","--conf'
    'ig","{source}/config/day-87-prefix-cache.json","--output","{work}/prefix-cache'
    '.json"],"component":"day-87-prefix-cache","elapsed_seconds":2.51,"error":null,'
    '"exit_code":0,"id":"prefix-cache-disaggregate","kind":"component","last_stderr'
    '_line":null,"last_stdout_line":"prefix_cache_report=b1b9c10b51a54928d7dcb4dee4'
    "1ce02ebbcc01a6103f996f966ded53781f7652 config=day-87-prefix-cache runs=18 cold"
    "_kv_matches=18/18 cells=18 verdicts_disaggregate_linkbound_colocate nvlink=9/0"
    '/9 infiniband=7/2/9 simulated_on_cpu=true vllm=false gpu=false timed=false","r'
    'an":true,"reason":null,"seal":"b1b9c10b51a54928d7dcb4dee41ce02ebbcc01a6103f996'
    'f966ded53781f7652","status":"passed"},{"argv":["{venv}/bin/ai-journey-prefix-c'
    'ache","verify","--report","{work}/prefix-cache.json","--config","{source}/conf'
    'ig/day-87-prefix-cache.json"],"component":"day-87-prefix-cache","elapsed_secon'
    'ds":1.19,"error":null,"exit_code":0,"id":"prefix-cache-verify","kind":"compone'
    'nt","last_stderr_line":null,"last_stdout_line":"verified_prefix_cache=b1b9c10b'
    "51a54928d7dcb4dee41ce02ebbcc01a6103f996f966ded53781f7652 config=day-87-prefix-"
    "cache runs=18 cold_kv_matches=18/18 cells=18 verdicts_disaggregate_linkbound_c"
    "olocate nvlink=9/0/9 infiniband=7/2/9 simulated_on_cpu=true vllm=false gpu=fal"
    'se timed=false","ran":true,"reason":null,"seal":"b1b9c10b51a54928d7dcb4dee41ce'
    '02ebbcc01a6103f996f966ded53781f7652","status":"passed"},{"argv":["{venv}/bin/a'
    'i-journey-spec-theory","cost","--config","{source}/config/day-88-spec-theory.j'
    'son","--output","{work}/spec-theory.json"],"component":"day-88-spec-theory","e'
    'lapsed_seconds":1.52,"error":null,"exit_code":0,"id":"spec-theory-cost","kind"'
    ':"component","last_stderr_line":null,"last_stdout_line":"spec_theory_report=33'
    "107336763433169a254141b2bfe883f4739538961c2eb1e6cc7e2069e49f43 config=day-88-s"
    "pec-theory gain_cells=54 table_4_point=9/12 table_4_range=12/12 simulation_cel"
    "ls=27 sampling_cases=8 cost_rows=32 boundary model=declared measured=false vll"
    'm=false gpu=false draft_model_run=false timed=false","ran":true,"reason":null,'
    '"seal":"33107336763433169a254141b2bfe883f4739538961c2eb1e6cc7e2069e49f43","sta'
    'tus":"passed"},{"argv":["{venv}/bin/ai-journey-spec-theory","verify","--report'
    '","{work}/spec-theory.json","--config","{source}/config/day-88-spec-theory.jso'
    'n"],"component":"day-88-spec-theory","elapsed_seconds":0.82,"error":null,"exit'
    '_code":0,"id":"spec-theory-verify","kind":"component","last_stderr_line":null,'
    '"last_stdout_line":"verified_spec_theory=33107336763433169a254141b2bfe883f4739'
    "538961c2eb1e6cc7e2069e49f43 config=day-88-spec-theory gain_cells=54 table_4_po"
    "int=9/12 table_4_range=12/12 simulation_cells=27 sampling_cases=8 cost_rows=32"
    " boundary model=declared measured=false vllm=false gpu=false draft_model_run=f"
    'alse timed=false","ran":true,"reason":null,"seal":"33107336763433169a254141b2b'
    'fe883f4739538961c2eb1e6cc7e2069e49f43","status":"passed"},{"argv":["{venv}/bin'
    '/ai-journey-radix-cache","schedule","--config","{source}/config/day-89-radix-c'
    'ache.json","--output","{work}/radix-cache.json"],"component":"day-89-radix-cac'
    'he","elapsed_seconds":13.97,"error":null,"exit_code":0,"id":"radix-cache-sched'
    'ule","kind":"component","last_stderr_line":null,"last_stdout_line":"radix_cach'
    "e_report=479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f0374 conf"
    "ig=day-89-radix-cache compare_runs=36 cold_kv_matches=36/36 schedule_runs=36 t"
    "heorem_lspf_bound=true cold_wait_fcfs=4,4,4,4 cold_wait_lspf=8,16,32,64 simula"
    'ted_on_cpu=true sglang=false vllm=false gpu=false timed=false","ran":true,"rea'
    'son":null,"seal":"479c37aa97386bab2b58c4f54ac7422005e3a913c56ec36203a57fab336f'
    '0374","status":"passed"},{"argv":["{venv}/bin/ai-journey-radix-cache","verify"'
    ',"--report","{work}/radix-cache.json","--config","{source}/config/day-89-radix'
    '-cache.json"],"component":"day-89-radix-cache","elapsed_seconds":6.5,"error":n'
    'ull,"exit_code":0,"id":"radix-cache-verify","kind":"component","last_stderr_li'
    'ne":null,"last_stdout_line":"verified_radix_cache=479c37aa97386bab2b58c4f54ac7'
    "422005e3a913c56ec36203a57fab336f0374 config=day-89-radix-cache compare_runs=36"
    " cold_kv_matches=36/36 schedule_runs=36 theorem_lspf_bound=true cold_wait_fcfs"
    "=4,4,4,4 cold_wait_lspf=8,16,32,64 simulated_on_cpu=true sglang=false vllm=fal"
    'se gpu=false timed=false","ran":true,"reason":null,"seal":"479c37aa97386bab2b5'
    '8c4f54ac7422005e3a913c56ec36203a57fab336f0374","status":"passed"},{"argv":["{v'
    'env}/bin/ai-journey-serve-load","verify","--report","{source}/config/day-90-re'
    'corded-serve-load-report.json","--config","{source}/config/day-90-recorded-ser'
    've-load-config.json"],"component":"day-87-serve-load","elapsed_seconds":0.7,"e'
    'rror":null,"exit_code":0,"id":"serve-load-verify-recorded","kind":"component",'
    '"last_stderr_line":null,"last_stdout_line":"verified_serve_load_measurement=3d'
    "f3156ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a9e8cd689c667 devices=cpu,mps"
    " skipped=none timed_passes=18 checked_passes=24 mismatched_passes=0 scope=loca"
    "l_engine_this_host load_before=5.45,4.43,4.19 load_after=5.45,4.43,4.19 vllm=f"
    'alse cuda=false nvidia_gpu=false cloud_instance=false","ran":true,"reason":nul'
    'l,"seal":"3df3156ebbf3ab7ea29ad07435aafa42ac2de2036fb594854d0a9e8cd689c667","s'
    'tatus":"passed"},{"argv":["{venv}/bin/ai-journey-spec-decode","verify","--repo'
    'rt","{source}/config/day-90-recorded-spec-decode-report.json","--config","{sou'
    'rce}/config/day-90-recorded-spec-decode-config.json"],"component":"day-88-spec'
    '-decode","elapsed_seconds":0.69,"error":null,"exit_code":0,"id":"spec-decode-v'
    'erify-recorded","kind":"component","last_stderr_line":null,"last_stdout_line":'
    '"verified_spec_decode_measurement=9af977348a2539490e2cf2ea141d30c02e3df217e89c'
    "0bc8f3f7c5bd3763d93f devices=cpu,mps skipped=none timed_passes=30 checked_pass"
    "es=40 mismatched_passes=0 scope=local_engine_this_host load_before=3.51,3.29,3"
    ".10 load_after=3.39,3.27,3.09 vllm=false cuda=false nvidia_gpu=false trained_m"
    'odel=false","ran":true,"reason":null,"seal":"9af977348a2539490e2cf2ea141d30c02'
    'e3df217e89c0bc8f3f7c5bd3763d93f","status":"passed"},{"argv":["{venv}/bin/ai-jo'
    'urney-radix-serve","verify","--report","{source}/config/day-90-recorded-radix-'
    'serve-report.json","--config","{source}/config/day-90-recorded-radix-serve-con'
    'fig.json"],"component":"day-89-radix-serve","elapsed_seconds":0.71,"error":nul'
    'l,"exit_code":0,"id":"radix-serve-verify-recorded","kind":"component","last_st'
    'derr_line":null,"last_stdout_line":"verified_radix_serve_measurement=7b8c30fc0'
    "754be6bfac9a7d93d60170962b6b438b5696954db87336d68d2b4ea devices=cpu,mps skippe"
    "d=none timed_passes=72 checked_passes=96 checked_sequences=384 mismatched_sequ"
    "ences=0 scope=local_engine_this_host load_before=3.97,4.99,4.33 load_after=4.1"
    "3,5.01,4.34 sglang=false vllm=false cuda=false nvidia_gpu=false cloud_instance"
    '=false","ran":true,"reason":null,"seal":"7b8c30fc0754be6bfac9a7d93d60170962b6b'
    '438b5696954db87336d68d2b4ea","status":"passed"},{"argv":["{venv}/bin/ai-journe'
    'y-metal-paged","verify","--report","{source}/config/day-90-recorded-metal-page'
    'd-report.json","--config","{source}/config/day-90-recorded-metal-paged-config.'
    'json"],"component":"day-86-metal-paged","elapsed_seconds":1.25,"error":null,"e'
    'xit_code":0,"id":"metal-paged-verify-recorded","kind":"component","last_stderr'
    '_line":null,"last_stdout_line":"verified_metal_paged_measurement=870913aee97bb'
    "39bfd1c027f1eb26d3b34544861127e0aa6e234260d29dc7fb1 correctness_cases=2 benchm"
    "ark_points=2 max_bound_ratio=3.422e-03 sentinel_rows=27408 hypotheses_held=5/7"
    " plan=78d19e67d8a7 bandwidth=105.37 scope=apple_gpu_metal_this_host load_befor"
    "e=10.49,13.58,13.80 load_after=10.49,13.58,13.80 cuda=false nvidia=false vllm="
    'false serving=false","ran":true,"reason":null,"seal":"870913aee97bb39bfd1c027f'
    '1eb26d3b34544861127e0aa6e234260d29dc7fb1","status":"passed"},{"argv":["{venv}/'
    'bin/ai-journey-serving-recovery","run","--source","{source}/data/day-19-demo-n'
    'ames.txt","--config","{source}/config/day-70-serving-recovery.json","--run-dir'
    '","{work}/serving"],"component":"day-70-serving-recovery","elapsed_seconds":1.'
    '21,"error":null,"exit_code":0,"id":"serving-recovery-run","kind":"component","'
    'last_stderr_line":null,"last_stdout_line":"{\\"duplicate_executions\\":0,\\"re'
    'covered\\":true,\\"report_sha256\\":\\"d40ac3448d9bc103952ebad0b704a75cd1ab5e8'
    '8a0e39b9de5751d42ce3ace5a\\",\\"requests\\":48,\\"run_id\\":\\"day-70-serving-'
    'recovery-c5c20a75744245aa\\",\\"summary_ms\\":{\\"detection_latency_ms\\":14.2'
    '6,\\"restart_latency_ms\\":146.431,\\"time_to_slo_recovery_ms\\":170.769,\\"un'
    'availability_ms\\":164.692},\\"verified\\":true}","ran":true,"reason":null,"se'
    'al":"d40ac3448d9bc103952ebad0b704a75cd1ab5e88a0e39b9de5751d42ce3ace5a","status'
    '":"passed"},{"argv":["{venv}/bin/ai-journey-serving-recovery","verify","--run-'
    'dir","{work}/serving"],"component":"day-70-serving-recovery","elapsed_seconds"'
    ':0.11,"error":null,"exit_code":0,"id":"serving-recovery-verify","kind":"compon'
    'ent","last_stderr_line":null,"last_stdout_line":"{\\"duplicate_executions\\":0'
    ',\\"recovered\\":true,\\"report_sha256\\":\\"d40ac3448d9bc103952ebad0b704a75cd'
    '1ab5e88a0e39b9de5751d42ce3ace5a\\",\\"requests\\":48,\\"run_id\\":\\"day-70-se'
    'rving-recovery-c5c20a75744245aa\\",\\"summary_ms\\":{\\"detection_latency_ms\\'
    '":14.26,\\"restart_latency_ms\\":146.431,\\"time_to_slo_recovery_ms\\":170.769'
    ',\\"unavailability_ms\\":164.692},\\"verified\\":true}","ran":true,"reason":nu'
    'll,"seal":"d40ac3448d9bc103952ebad0b704a75cd1ab5e88a0e39b9de5751d42ce3ace5a","'
    'status":"passed"},{"argv":["{venv}/bin/ai-journey-recovery","run","--source","'
    '{source}/data/day-19-demo-names.txt","--config","{source}/config/day-70-worker'
    '-recovery.json","--run-dir","{work}/worker"],"component":"day-70-worker-recove'
    'ry","elapsed_seconds":0.57,"error":null,"exit_code":0,"id":"worker-recovery-ru'
    'n","kind":"component","last_stderr_line":null,"last_stdout_line":"{\\"attempts'
    '\\":{\\"failed_attempt_id\\":\\"attempt-1-fa2ef73f37796af1\\",\\"failed_exit_c'
    'ode\\":-9,\\"parent_checkpoint_sha256\\":\\"e7338a7a0c555a2d3c53cd9c23575ba4ce'
    '42bfc8c49c274ccae5533e7a7b06bf\\",\\"resumed_attempt_id\\":\\"attempt-2-7ef333'
    'dd82265020\\",\\"resumed_exit_code\\":0},\\"evidence_boundary\\":\\"Measured l'
    "ocal CPU process-kill recovery on one host. This does not prove NVIDIA GPU, di"
    "stributed, serving, production, model-quality, cost, or learner-completion evi"
    'dence.\\",\\"experiment\\":{\\"config_sha256\\":\\"0583d91d674bfbd744ae56f828f'
    'd3aeae70c9f307e0c08c38dd4f45feaf3ab38\\",\\"run_id\\":\\"day-70-worker-recover'
    'y-0583d91d674bfbd7\\",\\"source_bytes\\":120,\\"source_sha256\\":\\"f3670d2697'
    '56a7b8800389c29599c25b2eccc63ca16e7b4f84b532d21f973411\\",\\"work_items\\":20,'
    '\\"workload_sha256\\":\\"74614a82b657487bd933b5cb15c3302d92a0dccddc6886df52a29'
    '279cee5c4b2\\"},\\"fault\\":{\\"checkpoint_interval\\":4,\\"fault_after_items'
    '\\":11,\\"mechanism\\":\\"process_kill\\"},\\"loss_assessment\\":{\\"duplicate'
    'd_committed_items\\":0,\\"durable_items_at_fault\\":8,\\"fault_observed_items'
    '\\":11,\\"final_items\\":20,\\"lost_uncheckpointed_items\\":3,\\"omitted_items'
    '\\":0,\\"replayed_items\\":3},\\"report_sha256\\":\\"5c17adbb22d8739eb9ef017dc'
    '296a731f4c980243d2079addb62e5c815a36dae\\",\\"schema_version\\":1,\\"timing\\"'
    ':{\\"detection_time_ms\\":4.133875,\\"failure_detected_ns\\":13794009190458,\\'
    '"fault_injected_ns\\":13794005056583,\\"recovery_completed_ns\\":1379408079112'
    '5,\\"recovery_time_ms\\":75.734542,\\"restart_delay_ms\\":7.825833,\\"restart_'
    'started_ns\\":13794017016291},\\"trace_sha256\\":\\"72333a0de4e87be82becf85b66'
    '8ff7bfff85b5fd59bd502818c6c9cfb59892b3\\"}","ran":true,"reason":null,"seal":"5'
    'c17adbb22d8739eb9ef017dc296a731f4c980243d2079addb62e5c815a36dae","status":"pas'
    'sed"},{"argv":["{venv}/bin/ai-journey-recovery","verify","--run-dir","{work}/w'
    'orker"],"component":"day-70-worker-recovery","elapsed_seconds":0.06,"error":nu'
    'll,"exit_code":0,"id":"worker-recovery-verify","kind":"component","last_stderr'
    '_line":null,"last_stdout_line":"{\\"attempts\\":{\\"failed_attempt_id\\":\\"at'
    'tempt-1-fa2ef73f37796af1\\",\\"failed_exit_code\\":-9,\\"parent_checkpoint_sha'
    '256\\":\\"e7338a7a0c555a2d3c53cd9c23575ba4ce42bfc8c49c274ccae5533e7a7b06bf\\",'
    '\\"resumed_attempt_id\\":\\"attempt-2-7ef333dd82265020\\",\\"resumed_exit_code'
    '\\":0},\\"evidence_boundary\\":\\"Measured local CPU process-kill recovery on '
    "one host. This does not prove NVIDIA GPU, distributed, serving, production, mo"
    'del-quality, cost, or learner-completion evidence.\\",\\"experiment\\":{\\"con'
    'fig_sha256\\":\\"0583d91d674bfbd744ae56f828fd3aeae70c9f307e0c08c38dd4f45feaf3a'
    'b38\\",\\"run_id\\":\\"day-70-worker-recovery-0583d91d674bfbd7\\",\\"source_by'
    'tes\\":120,\\"source_sha256\\":\\"f3670d269756a7b8800389c29599c25b2eccc63ca16e'
    '7b4f84b532d21f973411\\",\\"work_items\\":20,\\"workload_sha256\\":\\"74614a82b'
    '657487bd933b5cb15c3302d92a0dccddc6886df52a29279cee5c4b2\\"},\\"fault\\":{\\"ch'
    'eckpoint_interval\\":4,\\"fault_after_items\\":11,\\"mechanism\\":\\"process_k'
    'ill\\"},\\"loss_assessment\\":{\\"duplicated_committed_items\\":0,\\"durable_i'
    'tems_at_fault\\":8,\\"fault_observed_items\\":11,\\"final_items\\":20,\\"lost_'
    'uncheckpointed_items\\":3,\\"omitted_items\\":0,\\"replayed_items\\":3},\\"rep'
    'ort_sha256\\":\\"5c17adbb22d8739eb9ef017dc296a731f4c980243d2079addb62e5c815a36'
    'dae\\",\\"schema_version\\":1,\\"timing\\":{\\"detection_time_ms\\":4.133875,'
    '\\"failure_detected_ns\\":13794009190458,\\"fault_injected_ns\\":1379400505658'
    '3,\\"recovery_completed_ns\\":13794080791125,\\"recovery_time_ms\\":75.734542,'
    '\\"restart_delay_ms\\":7.825833,\\"restart_started_ns\\":13794017016291},\\"tr'
    'ace_sha256\\":\\"72333a0de4e87be82becf85b668ff7bfff85b5fd59bd502818c6c9cfb5989'
    '2b3\\"}","ran":true,"reason":null,"seal":"5c17adbb22d8739eb9ef017dc296a731f4c9'
    '80243d2079addb62e5c815a36dae","status":"passed"},{"argv":["{venv}/bin/ai-journ'
    'ey-telemetry-metrics","export","--config","{source}/config/day-73-telemetry-me'
    'trics.json","--serving-run-dir","{work}/serving","--worker-run-dir","{work}/wo'
    'rker","--output-dir","{work}/metrics"],"component":"day-73-telemetry","elapsed'
    '_seconds":0.47,"error":null,"exit_code":0,"id":"telemetry-metrics-export","kin'
    'd":"component","last_stderr_line":null,"last_stdout_line":"{\\"alerting_rules'
    '\\":11,\\"breached_objectives\\":[],\\"families\\":28,\\"firing_alerts\\":[],'
    '\\"recording_rules\\":3,\\"report_sha256\\":\\"02a052d61c1fd1224c2ac472afa7c36'
    '9783d74a1f84b5ce23fbf1d34c85c88f9\\",\\"samples\\":171,\\"scope\\":\\"local_cp'
    'u_lab\\",\\"series\\":45,\\"verified\\":true}","ran":true,"reason":null,"seal"'
    ':"02a052d61c1fd1224c2ac472afa7c369783d74a1f84b5ce23fbf1d34c85c88f9","status":"'
    'passed"},{"argv":["{venv}/bin/ai-journey-telemetry-metrics","verify","--output'
    '-dir","{work}/metrics","--serving-run-dir","{work}/serving","--worker-run-dir"'
    ',"{work}/worker","--config","{source}/config/day-73-telemetry-metrics.json"],"'
    'component":"day-73-telemetry","elapsed_seconds":0.11,"error":null,"exit_code":'
    '0,"id":"telemetry-metrics-verify","kind":"component","last_stderr_line":null,"'
    'last_stdout_line":"{\\"alerting_rules\\":11,\\"breached_objectives\\":[],\\"fa'
    'milies\\":28,\\"firing_alerts\\":[],\\"recording_rules\\":3,\\"report_sha256\\'
    '":\\"02a052d61c1fd1224c2ac472afa7c369783d74a1f84b5ce23fbf1d34c85c88f9\\",\\"sa'
    'mples\\":171,\\"scope\\":\\"local_cpu_lab\\",\\"series\\":45,\\"verified\\":tr'
    'ue}","ran":true,"reason":null,"seal":"02a052d61c1fd1224c2ac472afa7c369783d74a1'
    'f84b5ce23fbf1d34c85c88f9","status":"passed"},{"argv":["{venv}/bin/ai-journey-t'
    'elemetry-traces","export","--config","{source}/config/day-73-telemetry-traces.'
    'json","--serving-run-dir","{work}/serving","--worker-run-dir","{work}/worker",'
    '"--output-dir","{work}/traces"],"component":"day-73-telemetry","elapsed_second'
    's":0.49,"error":null,"exit_code":0,"id":"telemetry-traces-export","kind":"comp'
    'onent","last_stderr_line":null,"last_stdout_line":"{\\"export_sha256\\":\\"806'
    'd7c72baa0f8f86945de81decabcbbdd241a5bc65bb1807c9458e9cfc02d88\\",\\"kind\\":\\'
    '"ai-journey-telemetry-trace-export\\",\\"report_sha256\\":\\"31ffa167b1aaa330f'
    'c00e9b878e8061abb3503f876e6e4e2c028896ad965d1a3\\",\\"spans\\":117,\\"telemetr'
    'y_scope\\":\\"local-cpu-lab\\",\\"traces\\":[{\\"lab\\":\\"serving-recovery\\"'
    ',\\"run_id\\":\\"day-70-serving-recovery-c5c20a75744245aa\\",\\"traceparent\\"'
    ':\\"00-078788e77921b37a187c7f5e4cb33322-faf051f78c149f9b-01\\"},{\\"lab\\":\\"'
    'worker-recovery\\",\\"run_id\\":\\"day-70-worker-recovery-0583d91d674bfbd7\\",'
    '\\"traceparent\\":\\"00-b2764fc9926689c0d223bf8f00b2a646-334582ae72715d10-01\\'
    '"}],\\"verified\\":true}","ran":true,"reason":null,"seal":"31ffa167b1aaa330fc0'
    '0e9b878e8061abb3503f876e6e4e2c028896ad965d1a3","status":"passed"},{"argv":["{v'
    'env}/bin/ai-journey-telemetry-traces","verify","--report","{work}/traces/repor'
    't.json","--serving-run-dir","{work}/serving","--worker-run-dir","{work}/worker'
    '","--config","{source}/config/day-73-telemetry-traces.json"],"component":"day-'
    '73-telemetry","elapsed_seconds":0.13,"error":null,"exit_code":0,"id":"telemetr'
    'y-traces-verify","kind":"component","last_stderr_line":null,"last_stdout_line"'
    ':"{\\"export_sha256\\":\\"806d7c72baa0f8f86945de81decabcbbdd241a5bc65bb1807c94'
    '58e9cfc02d88\\",\\"kind\\":\\"ai-journey-telemetry-trace-export\\",\\"report_s'
    'ha256\\":\\"31ffa167b1aaa330fc00e9b878e8061abb3503f876e6e4e2c028896ad965d1a3\\'
    '",\\"spans\\":117,\\"telemetry_scope\\":\\"local-cpu-lab\\",\\"traces\\":[{\\"'
    'lab\\":\\"serving-recovery\\",\\"run_id\\":\\"day-70-serving-recovery-c5c20a75'
    '744245aa\\",\\"traceparent\\":\\"00-078788e77921b37a187c7f5e4cb33322-faf051f78'
    'c149f9b-01\\"},{\\"lab\\":\\"worker-recovery\\",\\"run_id\\":\\"day-70-worker-'
    'recovery-0583d91d674bfbd7\\",\\"traceparent\\":\\"00-b2764fc9926689c0d223bf8f0'
    '0b2a646-334582ae72715d10-01\\"}],\\"verified\\":true}","ran":true,"reason":nul'
    'l,"seal":"31ffa167b1aaa330fc00e9b878e8061abb3503f876e6e4e2c028896ad965d1a3","s'
    'tatus":"passed"},{"argv":["{venv}/bin/ai-journey-telemetry-traces","dashboard"'
    ',"--config","{source}/config/day-73-telemetry-traces.json","--output-dir","{wo'
    'rk}/dashboard"],"component":"day-73-telemetry","elapsed_seconds":0.09,"error":'
    'null,"exit_code":0,"id":"telemetry-dashboard","kind":"component","last_stderr_'
    'line":null,"last_stdout_line":"{\\"dashboard_sha256\\":\\"c2e89b674eb002ad0540'
    'f081bcfc190c22d514ca80ebfdc8c3f0491e5b7b2013\\",\\"kind\\":\\"ai-journey-telem'
    'etry-dashboard\\",\\"panels\\":7,\\"report_sha256\\":\\"6ebb4c79439df3aa0dbfb9'
    '5cad6fa02f7e853dd6a899fcc9929c402c22a69acd\\",\\"schema_version\\":39,\\"targe'
    'ts\\":12,\\"telemetry_scope\\":\\"local-cpu-lab\\",\\"uid\\":\\"ai-journey-day'
    '-73-recovery\\",\\"verified\\":true}","ran":true,"reason":null,"seal":"6ebb4c7'
    '9439df3aa0dbfb95cad6fa02f7e853dd6a899fcc9929c402c22a69acd","status":"passed"},'
    '{"argv":["{venv}/bin/ai-journey-telemetry-traces","verify","--report","{work}/'
    'dashboard/report.json","--config","{source}/config/day-73-telemetry-traces.jso'
    'n"],"component":"day-73-telemetry","elapsed_seconds":0.1,"error":null,"exit_co'
    'de":0,"id":"telemetry-dashboard-verify","kind":"component","last_stderr_line":'
    'null,"last_stdout_line":"{\\"dashboard_sha256\\":\\"c2e89b674eb002ad0540f081bc'
    'fc190c22d514ca80ebfdc8c3f0491e5b7b2013\\",\\"kind\\":\\"ai-journey-telemetry-d'
    'ashboard\\",\\"panels\\":7,\\"report_sha256\\":\\"6ebb4c79439df3aa0dbfb95cad6f'
    'a02f7e853dd6a899fcc9929c402c22a69acd\\",\\"schema_version\\":39,\\"targets\\":'
    '12,\\"telemetry_scope\\":\\"local-cpu-lab\\",\\"uid\\":\\"ai-journey-day-73-re'
    'covery\\",\\"verified\\":true}","ran":true,"reason":null,"seal":"6ebb4c79439df'
    '3aa0dbfb95cad6fa02f7e853dd6a899fcc9929c402c22a69acd","status":"passed"}],"summ'
    'ary":{"failed":0,"isolated":true,"passed":29,"passed_all":true,"pinned_seals":'
    '14,"pinned_seals_matched":14,"skipped":0,"steps":29,"torch_found":false},"whee'
    'l":{"bytes":2950334,"file":"ajay_ai_journey-0.1.0-py3-none-any.whl","sha256":"'
    '2ea646c7c7a7fd97b1c52af7d15eca17076049e5ffbe9a97710c54c7bb48ad4d","source_date'
    '_epoch":1796631216}}'
)


def recorded():
    return json.loads(RECORDED_AUDIT_JSON)


def second():
    return json.loads(SECOND_AUDIT_JSON)


def steps():
    return {item["id"]: item for item in recorded()["steps"]}


def write_report(tmp_path):
    path = tmp_path / "platform-audit.json"
    path.write_text(RECORDED_AUDIT_JSON + "\n", encoding="ascii")
    return path


def test_the_recorded_report_is_canonical_and_keeps_its_seal():
    report = recorded()
    body = {key: value for key, value in report.items() if key != "report_sha256"}

    assert canonical_json_bytes(report).decode("ascii") == RECORDED_AUDIT_JSON
    assert report["report_sha256"] == RECORDED_SHA256 == canonical_sha256(body)
    for text in ("/Users/", "/private/", "/tmp/", "/home/"):
        assert text not in RECORDED_AUDIT_JSON


def test_the_recorded_report_verifies_against_the_audit_plan():
    payload = (RECORDED_AUDIT_JSON + "\n").encode("ascii")

    facts = verify_report(recorded(), load_config(PLAN), payload=payload)

    assert verified_line(facts) == (
        f"verified_platform_audit={RECORDED_SHA256} steps=29 passed=29 "
        f"pinned_seals=14/14 commit={RECORDED_COMMIT[:12]} "
        f"wheel_sha256={RECORDED_WHEEL_SHA256} numpy_source=find-links isolated=true"
    )


def test_the_cli_verifies_the_recorded_file(tmp_path, capsys):
    path = write_report(tmp_path)

    code = main(["verify", "--report", str(path), "--config", str(PLAN)])

    assert code == EXIT_OK
    assert capsys.readouterr().out.startswith(
        f"verified_platform_audit={RECORDED_SHA256} steps=29 passed=29 "
    )


def test_the_recorded_run_names_its_host_commit_and_environment():
    report = recorded()

    assert report["commit"] == {
        "commit": RECORDED_COMMIT,
        "tree": "a4706edabb0c058ffbfddf41c54af8b585c8c94d",
        "commit_time": 1796631216,
        "dirty": False,
        "dirty_entries": 0,
    }
    assert report["host"] == {
        "system": "Darwin",
        "release": "27.2.0",
        "platform": "macOS-27.2.1-arm64-arm-64bit",
        "machine": "arm64",
        "cpu_count": 11,
        "cpu_model": "Apple M3 Pro",
        "cpu_model_source": "sysctl machdep.cpu.brand_string",
        "memory_bytes": 19327352832,
        "memory_source": "sysctl hw.memsize",
    }
    assert report["audit_python"] == {
        "version": "3.11.14",
        "implementation": "CPython",
        "in_virtual_environment": True,
        "build_version": "1.2.2.post1",
        "setuptools_version": "84.2.1",
    }
    assert report["wheel"] == {
        "file": "ajay_ai_journey-0.1.0-py3-none-any.whl",
        "sha256": RECORDED_WHEEL_SHA256,
        "bytes": 2950334,
        "source_date_epoch": 1796631216,
    }
    assert report["numpy_source"]["wheels"] == [
        {
            "file": "numpy-1.26.4-cp311-cp311-macosx_11_0_arm64.whl",
            "sha256": NUMPY_WHEEL_SHA256,
            "bytes": 13997127,
        }
    ]
    assert report["pip_freeze"] == [
        "ajay-ai-journey @ file://{output}/dist/"
        f"ajay_ai_journey-0.1.0-py3-none-any.whl#sha256={RECORDED_WHEEL_SHA256}",
        "numpy==1.26.4",
        "pip==24.0",
        "setuptools==79.0.1",
    ]
    assert (report["started_utc"], report["finished_utc"]) == (
        "2026-12-07T08:14:02Z",
        "2026-12-07T08:14:49Z",
    )
    assert report["load_average_before"] == [3.0, 3.05, 3.67]
    assert report["load_average_after"] == [2.95, 3.05, 3.64]


def test_the_new_environment_was_isolated_and_held_no_torch():
    environment = recorded()["environment"]

    assert environment["prefix_differs_from_base_prefix"] is True
    assert environment["ai_journey_in_prefix"] is True
    assert environment["ai_journey_file"] == (
        "lib/python3.11/site-packages/ai_journey/__init__.py"
    )
    assert environment["path_entries_in_repository"] == 0
    assert environment["path_entries_in_other_site_packages"] == 0
    assert (environment["torch_found"], environment["numpy_version"]) == (
        False,
        "1.26.4",
    )


def test_pip_named_the_dependencies_that_the_audit_leaves_out():
    numpy = steps()["install-numpy"]

    assert numpy["status"] == "passed"
    assert numpy["last_stderr_line"] == (
        "ajay-ai-journey 0.1.0 requires torch<3,>=2.2, which is not installed."
    )


def test_the_recorded_times_of_the_slow_steps():
    elapsed = {key: item["elapsed_seconds"] for key, item in steps().items()}

    assert elapsed["build-wheel"] == 9.59
    assert elapsed["radix-cache-schedule"] == 9.42
    assert round(sum(elapsed.values()), 2) == 47.4
    assert recorded()["summary"]["passed"] == 29


def test_a_resealed_edit_of_the_recorded_report_fails(tmp_path, capsys):
    report = recorded()
    report["steps"][-1]["exit_code"] = 1
    body = {key: value for key, value in report.items() if key != "report_sha256"}
    report["report_sha256"] = canonical_sha256(body)
    path = tmp_path / "edited.json"
    path.write_bytes(canonical_json_bytes(report) + b"\n")

    with pytest.raises(PlatformReleaseVerificationError, match="derived fields"):
        verify_report(copy.deepcopy(report), load_config(PLAN))
    code = main(["verify", "--report", str(path), "--config", str(PLAN)])
    assert code == EXIT_REJECTED
    assert "derived fields differ" in capsys.readouterr().err


WITHOUT_NUMPY_OR_TORCH = """
import sys
sys.modules["numpy"] = None
sys.modules["torch"] = None
from ai_journey.platform_release_cli import main
sys.exit(main(["verify", "--report", sys.argv[1], "--config", sys.argv[2]]))
"""


def test_the_recorded_file_verifies_without_numpy_or_torch(tmp_path):
    path = write_report(tmp_path)

    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_NUMPY_OR_TORCH, str(path), str(PLAN)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(f"verified_platform_audit={RECORDED_SHA256} ")


def test_the_second_audit_of_the_commit_built_the_same_wheel():
    payload = (SECOND_AUDIT_JSON + "\n").encode("ascii")
    first, other = recorded(), second()

    facts = verify_report(other, load_config(PLAN), payload=payload)

    assert canonical_json_bytes(other).decode("ascii") == SECOND_AUDIT_JSON
    assert facts["report_sha256"] == SECOND_SHA256 != RECORDED_SHA256
    assert other["commit"] == first["commit"]
    assert other["commit"]["commit"] == RECORDED_COMMIT
    # Two builds of one commit, in two runs, gave the same wheel bytes.
    assert other["wheel"] == first["wheel"]
    assert other["started_utc"] > first["finished_utc"]
    assert (other["started_utc"], other["finished_utc"]) == (
        "2026-12-07T19:06:04Z",
        "2026-12-07T19:07:03Z",
    )
    assert other["summary"] == first["summary"]
    for text in ("/Users/", "/private/", "/tmp/", "/home/"):
        assert text not in SECOND_AUDIT_JSON


def strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


def test_the_only_absolute_path_in_the_reports_is_the_path_of_git():
    # The redactor replaces each root of the audit. A path outside the roots,
    # such as the path of git, stays in the report.
    for report in (recorded(), second()):
        found = {
            token
            for text in strings(report)
            for token in text.replace('"', " ").replace("=", " ").split()
            if token.startswith("/")
        }

        assert found == {"/usr/bin/git"}
        assert steps()["source-archive"]["argv"][0] == "/usr/bin/git"
