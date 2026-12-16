"""The run script's plan checks (docs/decisions/0002-rerun-101-sites.sh), through the real shell.

Round 2 of review found that the depth power-law allowlist rejected every real nonempty plan:
Snakemake 9 prints its job summary twice in a dry run, and the old filter let the second
summary's headings through as rule names. These tests source the script's own functions and
run them on dry runs of a scratch Snakefile with the installed Snakemake: an empty plan, one
rule, two rules, a forbidden rule, a rule outside the allowlist, and a dry run that fails.
"""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'docs/decisions/0002-rerun-101-sites.sh'
SNAKEMAKE = ROOT / '.venv/bin/snakemake'
SNAKEFILE = '''
rule depth_resolved_powerlaw:
    output: "mock.csv"
    shell: "false"

rule plot_fig4b_powerlaw:
    input: "mock.csv"
    output: "mock.png"
    shell: "false"

rule fetch_npp:
    output: "npp.csv"
    shell: "false"

rule reads_npp:
    input: "npp.csv"
    output: "reads_npp.csv"
    shell: "false"

rule other:
    output: "other.csv"
    shell: "false"
'''
ALLOWED = 'depth_resolved_powerlaw plot_fig4b_powerlaw'

pytestmark = pytest.mark.skipif(not SNAKEMAKE.exists(), reason='needs the project environment')


@pytest.fixture
def workflow(tmp_path):
    (tmp_path / 'Snakefile').write_text(SNAKEFILE)
    return tmp_path


def shell(workflow, commands):
    """Source the script and run `commands` in the scratch workflow; (exit code, output)."""
    env = dict(os.environ, SNAKEMAKE=str(SNAKEMAKE))
    done = subprocess.run(['bash', '-c', f'source "{SCRIPT}"; {commands}'], cwd=workflow, env=env,
                          capture_output=True, text=True, timeout=120)
    return done.returncode, done.stdout + done.stderr


def depth_plan(workflow, *targets):
    """The oort-experiments stage's check: one dry run, then the allowlist."""
    return shell(workflow, f'dry_plan -- {" ".join(targets)}; refuse_plan {ALLOWED}; echo "PLAN<$PLAN>"')


def test_two_rules_print_two_summaries_and_both_rules_pass_the_allowlist(workflow):
    code, raw = shell(workflow, f'"$SNAKEMAKE" -n --rerun-triggers mtime -- mock.png 2>&1')
    assert raw.count('Job stats:') == 2  # the output round 2 found the old filter could not read
    code, out = depth_plan(workflow, 'mock.png')
    assert code == 0, out
    assert 'PLAN<depth_resolved_powerlaw\nplot_fig4b_powerlaw>' in out


def test_one_rule(workflow):
    (workflow / 'mock.csv').write_text('made\n')
    code, out = depth_plan(workflow, 'mock.png')
    assert code == 0 and 'PLAN<plot_fig4b_powerlaw>' in out, out


def test_an_empty_plan(workflow):
    (workflow / 'mock.csv').write_text('made\n')
    (workflow / 'mock.png').write_text('made\n')
    os.utime(workflow / 'mock.csv', (1e9, 1e9))
    code, out = depth_plan(workflow, 'mock.png')
    assert code == 0 and 'PLAN<>' in out, out


def test_a_forbidden_rule_is_refused(workflow):
    code, out = depth_plan(workflow, 'mock.png', 'reads_npp.csv')
    assert code == 3 and 'reruns step 01 or the NPP query: fetch_npp' in out, out
    assert 'PLAN<' not in out


def test_the_forbidden_rule_is_refused_without_an_allowlist_too(workflow):
    code, out = shell(workflow, 'guard_plan -- reads_npp.csv; echo passed')
    assert code == 3 and 'fetch_npp' in out and 'passed' not in out, out
    # Control: a plan without it passes the same guard.
    code, out = shell(workflow, 'guard_plan -- other.csv; echo "passed $PLAN"')
    assert code == 0 and 'passed other' in out, out


def test_a_rule_outside_the_allowlist_is_refused(workflow):
    code, out = depth_plan(workflow, 'mock.png', 'other.csv')
    assert code == 3 and 'would also run other' in out, out


def test_a_failed_dry_run_stops_instead_of_reading_as_an_empty_plan(workflow):
    code, out = depth_plan(workflow, 'nothing_makes_this.csv')
    assert code == 3 and 'STOP: the dry run failed' in out, out
    assert 'PLAN<' not in out
