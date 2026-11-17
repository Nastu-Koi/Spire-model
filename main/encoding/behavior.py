"""Static monster move rules, attached to enemy tokens as local programs.

This catalog describes possible transitions. It never predicts a sampled move,
reads a live AI state, or evaluates a condition involving hidden state. In
particular random edge weights/repetition constraints are symbolic rules, not
claims about the probability of the next visible intent.
"""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from main.encoding.fields import fields_of
from main.encoding.programs import Effect

CATALOG = Path(__file__).with_name('monster_behaviors.json')
RELATIONS = ('behavior_contains', 'behavior_within', 'behavior_fixed',
             'behavior_random', 'behavior_conditional', 'behavior_initial',
             'behavior_rule', 'behavior_next', 'behavior_previous')
KINDS = ('behavior', 'behavior_move', 'behavior_random', 'behavior_conditional',
         'behavior_rule', 'behavior_unknown', 'behavior_partial')
WORDS = re.compile(r'[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\w\s]')


@lru_cache(maxsize=1)
def catalog():
    value=json.loads(CATALOG.read_text())
    if value['format']!='monster-behavior-rules-v1':
        raise ValueError('Unknown monster behavior catalog')
    game = Path(__file__).resolve().parents[2] / 'sts2-cli/lib/sts2.dll'
    if hashlib.sha256(game.read_bytes()).hexdigest() != value['game_sha256']:
        raise ValueError('Monster behavior catalog does not match the installed game')
    return value['monsters']


def digest():
    return hashlib.sha256(CATALOG.read_bytes()).hexdigest()


def _tokens(text):
    # State identifiers stay graph-local; rule words share semantics across monsters.
    text=re.sub(r'(?<=[a-z0-9])(?=[A-Z])',' ',text).replace('_',' ')
    return WORDS.findall(text.lower())


def _texts(entry):
    for state in entry.get('states',[]):
        yield state['id']
        yield from state['intents']
        yield from state['rules']
    for edge in entry.get('edges',[]):
        yield edge['rule']
    for key,value in entry.get('formulas',{}).items():
        yield key+' = '+value


def symbols():
    result={'kind='+kind for kind in KINDS}
    result|={'number=<number>', 'known=True','known=False'}
    for entry in catalog().values():
        for text in _texts(entry):
            result.update('word='+w for w in _tokens(text) if not w[0].isdigit())
    return result


@lru_cache(maxsize=256)
def program(content_id):
    entry=catalog().get(content_id,dict(coverage='unknown',states=[],edges=[],initial=[]))
    effect=Effect(nodes=[fields_of(dict(kind='behavior',known=entry['coverage']!='unknown'))])
    effect.nodes.append(fields_of(dict(kind='behavior_'+entry['coverage'])))
    effect.edges.extend([(0,1,'behavior_contains'),(1,0,'behavior_within')])
    states={}
    def text(parent,value):
        previous=None
        for word in _tokens(value):
            node=fields_of({'number':float(word)} if word[0].isdigit() else {'word':word})
            i=len(effect.nodes);effect.nodes.append(node)
            effect.edges.extend([(parent,i,'behavior_rule'),(i,parent,'behavior_within')])
            if previous is not None:
                effect.edges.extend([(previous,i,'behavior_next'),(i,previous,'behavior_previous')])
            previous=i
    for state in entry['states']:
        i=len(effect.nodes);states[state['id']]=i
        effect.nodes.append(fields_of(dict(kind='behavior_'+state['kind'])))
        effect.edges.extend([(0,i,'behavior_contains'),(i,0,'behavior_within')])
        text(i,state['id']+' '+' '.join(state['intents']+state['rules']))
    for edge in entry['edges']:
        source,target=states.get(edge['source']),states.get(edge['target'])
        if source is None or target is None:
            raise ValueError('Unresolved static behavior edge')
        effect.edges.append((source,target,'behavior_'+edge['kind']))
        if edge['rule']:
            i=len(effect.nodes);effect.nodes.append(fields_of(dict(kind='behavior_rule', position=edge.get('order', 0))))
            effect.edges.extend([(source,i,'behavior_rule'),(i,target,'behavior_'+edge['kind'])])
            text(i,edge['rule'])
    # Multiple initial possibilities are not resolved from a private spawn flag.
    for initial in entry['initial']:
        if initial in states:effect.edges.append((0,states[initial],'behavior_initial'))
    for name,formula in entry.get('formulas',{}).items():
        text(0,name+' = '+formula)
    return effect
