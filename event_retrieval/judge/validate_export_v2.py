"""Validate prepared v2 input packages without scoring or loading checkpoints."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .export_v2 import read, sha, digest, write_json


def validate(out):
    manifest = json.loads((out/'manifest.json').read_text())
    summary = json.loads((out/'summary.json').read_text())
    assert manifest['judge']['status'] == 'not_run'
    for name, checksum in manifest['input_artifacts_sha256'].items():
        assert sha(out/name) == checksum, name
    questions = list(read(out/'answers_by_question.jsonl'))
    answers = list(read(out/'answer_inputs.jsonl'))
    waits = list(read(out/'wait_inputs.jsonl'))
    tasks = {q['task_id']:q for q in questions}
    assert len(tasks)==len(questions)==summary['questions']
    assert len(answers)==summary['answer_candidates'] and len(waits)==summary['wait_decisions']
    assert dict(Counter(r['answer_source'] for r in answers)) == summary['answer_sources']
    counts=Counter(r['task_id'] for r in answers if r['answer_source'].startswith('gt_'))
    assert counts==Counter({key:1 for key in tasks})
    assert sum(r['answer_source'].startswith('natural_') for r in answers)==len(tasks)-summary['natural_missing_answer']
    checked = {}
    all_ids = set()
    for kind, records in [('answer',answers),('wait',waits)]:
        prompt=(out/(kind+'_prompt.txt')).read_text().rstrip('\n')
        requests={r['record_id']:r for r in read(out/(kind+'_requests.jsonl'))}
        assert len(requests)==sum(kind=='answer' or r['reason_present'] for r in records)
        for r in records:
            assert r['record_id'] not in all_ids
            all_ids.add(r['record_id'])
            payload=r['judge_input']
            allowed={'question','query_time','current_time','frames'}|({'reference_answer','candidate_answer'} if kind=='answer' else {'reason'})
            assert set(payload)==allowed
            assert r['task_id'] in tasks
            assert payload['question']==tasks[r['task_id']]['question']
            assert payload['current_time']==r['current_time']
            if kind=='answer':
                assert payload['candidate_answer']==r['candidate_answer']
                assert r['forced_used']==(r['answer_source']=='gt_forced')
                if r['answer_source'].startswith('natural_'):
                    assert tasks[r['task_id']]['natural_answer']==r['candidate_answer']
                    assert tasks[r['task_id']]['first_answer_time']==r['current_time']
            assert r['input_sha256']==digest(dict(prompt=prompt,input=payload,policy=manifest['frame_policy']))
            if r['record_id'] in requests:
                assert requests[r['record_id']]['judge_input']==payload
                assert requests[r['record_id']]['input_sha256']==r['input_sha256']
            for image in r['frames']:
                assert image['pts'] <= r['current_time']
                assert image['width']<=640 and image['height']<=640
                name=image['path']
                if name not in checked:
                    checked[name]=sha(out/name)
                assert checked[name]==image['sha256'], name
            assert payload['frames']==[{k:v for k,v in x.items() if k in ('path','pts','sha256','width','height')} for x in r['frames']]
    result=dict(status='passed',epoch=manifest['epoch'],questions=len(questions),answer_candidates=len(answers),
                wait_records=len(waits),unique_images_checked=len(checked),
                checked=['artifact SHA256','image existence/SHA256/resolution','all frame PTS <= response time',
                         'GT/natural counts and missing-answer denominators','forced_used groups',
                         'blinded request field whitelist','per-record input SHA256'],
                not_performed=['LLM grading','human calibration','independent re-hash of 25GB checkpoint'])
    write_json(out/'validation.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    args=p.parse_args();print(json.dumps(validate(args.out),ensure_ascii=False))
