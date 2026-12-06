import json
from pathlib import Path
import numpy as np
import pytest
from bezierlm.svg import validate,extract,render,similarity,SVGError
from bezierlm.data import synthetic,build,read_jsonl,write_jsonl,import_quickdraw,split_for
from bezierlm.teacher import FixtureTeacher,UnlimitedSVG
from bezierlm.model import encode_example,evaluate,collate

GOOD='<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="20" fill="red"/></svg>'
@pytest.mark.parametrize('bad', [
    '<svg viewBox="0 0 1 1"><script>alert(1)</script></svg>',
    '<svg viewBox="0 0 1 1"><image href="data:image/png;base64,AAAA"/></svg>',
    '<svg viewBox="0 0 1 1"><circle r="1" onclick="x()"/></svg>',
    '<svg viewBox="0 0 1 1"><path d="M0 0" fill="url(https://example.com/x)"/></svg>',
    '<svg viewBox="0 0 1 1"><style>@import url(x)</style><circle r="1"/></svg>',
    '<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/passwd">]><svg>&x;</svg>',
    '<svg viewBox="0 0 0 1"><circle r="1"/></svg>',
    '<svg viewBox="0 0 1 1"><circle r="1" fill="url(#missing)"/></svg>',
    '<svg viewBox="0 0 1 1"><circle r="1e99"/></svg>',
    '<svg viewBox="0 0 1 1"><g/></svg>',
    '<svg viewBox="0 0 1 1"><circle r="1"/><svg/></svg>',
])
def test_reject(bad):
    with pytest.raises(SVGError): validate(bad)

def test_render():
    s=validate(GOOD);img=render(s)
    assert img.size==(256,256)
    assert similarity(img,img)['foreground_similarity']==1
    assert extract('```svg\n'+GOOD+'\n```')==GOOD
    with pytest.raises(SVGError): extract(GOOD+GOOD)

def test_gradient():
    s='<svg viewBox="0 0 10 10"><defs><linearGradient id="g"><stop offset="0" stop-color="red"/><stop offset="1" stop-color="blue"/></linearGradient></defs><rect width="10" height="10" fill="url(#g)"/></svg>'
    assert render(s).size==(256,256)

def test_pipeline(tmp_path):
    data=tmp_path/'fixture';out=tmp_path/'run';synthetic(data,80)
    summary=build([data/'manifest.jsonl'],out,FixtureTeacher(),threshold=.98,max_items=80)
    assert summary['attempted']==80 and summary['accepted_before_dedup']==80 and summary['errors']==0
    assert all(summary['pairs'][k]>0 for k in ('train','validation','test'))
    groups=[{r['group_id'] for r in read_jsonl(out/f'{k}.jsonl')} for k in ('train','validation','test')]
    assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    assert build([data/'manifest.jsonl'],out,FixtureTeacher(),threshold=.98,max_items=80)==summary
    with pytest.raises(ValueError): build([data/'manifest.jsonl'],out,FixtureTeacher(),threshold=.5)

def test_license_gate(tmp_path):
    data=tmp_path/'fixture';synthetic(data,1);rows=list(read_jsonl(data/'manifest.jsonl'));rows[0]['rights_reviewed']=False
    write_jsonl(data/'manifest.jsonl',rows)
    with pytest.raises(ValueError,match='provenance'): build([data/'manifest.jsonl'],tmp_path/'run',FixtureTeacher())

def test_quickdraw_adapter(tmp_path):
    array=np.zeros((3,784),dtype=np.uint8);array[0,100:120]=255;array[1,200:220]=255;array[2]=array[0]
    source=tmp_path/'full_numpy_bitmap_cat.npy';np.save(source,array)
    dest=tmp_path/'import';assert import_quickdraw(source,dest,10,10)==2
    rows=list(read_jsonl(dest/'manifest.jsonl'));assert rows[0]['label']=='cat' and rows[0]['license']=='CC-BY-4.0'
    assert (dest/rows[0]['image']).exists()
    assert rows[0]['rights_reviewed'] is False
    assert import_quickdraw(source,dest,10,10,rights_reviewed=True)==2
    assert next(read_jsonl(dest/'manifest.jsonl'))['rights_reviewed'] is True

def test_teacher_opt_in():
    with pytest.raises(ValueError,match='custom code'): UnlimitedSVG('main')

def test_prompt_mask_and_truncation():
    class Tok:
        eos_token_id=99
        def apply_chat_template(self,*a,**k):return [1,2,3]
        def __call__(self,*a,**k):return {'input_ids':[4,5,6]}
    row={'prompt':'red circle','svg':GOOD};r=encode_example(Tok(),row,10)
    assert r['labels']==[-100,-100,-100,4,5,6,99]
    assert encode_example(Tok(),row,6) is None

def test_evaluate_failure_accounting(tmp_path):
    path=tmp_path/'test.jsonl';write_jsonl(path,[{'prompt':'a','svg':GOOD,'group_id':'a'},{'prompt':'b','svg':GOOD,'group_id':'b'}])
    class MockStudent:
        def generate(self,prompt,max_tokens):return GOOD if prompt=='a' else '<svg>'
    summary=evaluate(MockStudent(),path,tmp_path/'results')
    assert summary['valid_rate']==.5 and summary['mean_foreground_similarity_all']==.5

def test_split_is_deterministic(): assert split_for('example')==split_for('example')
