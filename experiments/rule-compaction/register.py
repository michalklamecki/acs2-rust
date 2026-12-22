import argparse
import sys

from protocol import (HERE, dump, evaluation_protocol, intervention_draft, intervention_specifications, load, online_protocol,
                      online_specifications, reliability_protocol, reliability_specifications, sha256,
                      shadow_protocol)

SHADOW = HERE / 'shadow-protocol.json'
INTERVENTION = HERE / 'intervention-draft.json'
APPROVAL = HERE / 'approval.json'
ONLINE = HERE / 'online-protocol.json'
ONLINE_APPROVAL = HERE / 'online-approval.json'
EVALUATION = HERE / 'evaluation-protocol.json'
EVALUATION_APPROVAL = HERE / 'evaluation-approval.json'
RELIABILITY = HERE / 'reliability-protocol.json'
RELIABILITY_APPROVAL = HERE / 'reliability-approval.json'


def outputs():
    result = {INTERVENTION.parent / 'specifications' / name: dump(value)
              for name, value in intervention_specifications().items()}
    result[INTERVENTION] = dump(intervention_draft())
    result.update({INTERVENTION.parent / 'specifications' / name: dump(value)
                   for name, value in {**online_specifications(), **reliability_specifications()}.items()})
    result[SHADOW] = dump(shadow_protocol())
    result[ONLINE] = dump(online_protocol())
    result[EVALUATION] = dump(evaluation_protocol())
    result[RELIABILITY] = dump(reliability_protocol())
    return result


def approval_problem():
    if not APPROVAL.exists():
        return 'approval.json is missing'
    approval = load(APPROVAL)
    registration = load(SHADOW)
    if approval.get('approved') is not True or approval.get('plan_sha256') != sha256(SHADOW):
        return 'approval.json does not carry the hash of shadow-protocol.json'
    if approval.get('phase_cpu_hour_limit') != registration['cost']['cpu_hour_ceiling']:
        return 'approval.json carries another CPU-hour ceiling than shadow-protocol.json'
    return None


def online_approval_problem():
    if not ONLINE_APPROVAL.exists():
        return None
    approval = load(ONLINE_APPROVAL)
    if approval.get('approved') is not True or approval.get('plan_sha256') != sha256(ONLINE):
        return 'online-approval.json does not carry the hash of online-protocol.json'
    if approval.get('phase_cpu_hour_limit') != load(ONLINE)['execution']['grid']['phase_cpu_hour_limit']:
        return 'online-approval.json carries another CPU-hour ceiling than online-protocol.json'
    return None


def evaluation_approval_problem():
    if not EVALUATION_APPROVAL.exists():
        return None
    approval = load(EVALUATION_APPROVAL)
    if approval.get('approved') is not True or approval.get('plan_sha256') != sha256(EVALUATION):
        return 'evaluation-approval.json does not carry the hash of evaluation-protocol.json'
    if approval.get('phase_cpu_hour_limit') != load(EVALUATION)['execution']['phase_cpu_hour_limit']:
        return 'evaluation-approval.json carries another CPU-hour ceiling than evaluation-protocol.json'
    return None


def reliability_approval_problem():
    if not RELIABILITY_APPROVAL.exists():
        return None
    approval = load(RELIABILITY_APPROVAL)
    if approval.get('approved') is not True or approval.get('plan_sha256') != sha256(RELIABILITY):
        return 'reliability-approval.json does not carry the hash of reliability-protocol.json'
    if approval.get('phase_cpu_hour_limit') != load(RELIABILITY)['cost']['cpu_hour_ceiling']:
        return 'reliability-approval.json carries another CPU-hour ceiling than reliability-protocol.json'
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    arguments = parser.parse_args()
    stale = []
    for path, content in outputs().items():
        if arguments.check:
            if not path.exists() or path.read_text() != content:
                stale.append(path.name)
        else:
            path.write_text(content)
    if stale:
        sys.exit('registration differs from its generator: ' + ', '.join(stale))
    if arguments.check:
        problem = approval_problem() or online_approval_problem() or evaluation_approval_problem() or reliability_approval_problem()
        if problem:
            sys.exit(problem)


if __name__ == '__main__':
    main()
