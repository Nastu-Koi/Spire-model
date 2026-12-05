"""Build the ordered public-state-v7 entity and relation suffix appended by the decision presenter."""
import gzip,json,re
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from . import public_cards, public_items
from .training_actions import MissingActionData, decision_index, SELECTION_FIELDS


@lru_cache(maxsize=4)
def event_catalog(game,adapter):
    root=Path(__file__).resolve().parents[1]/'versions'
    with gzip.open(root/f'{game}.{adapter}.public-events.json.gz','rt') as stream:data=json.load(stream)
    if (data['game'],data['adapter'])!=(game,adapter):
        raise ValueError('Event projection belongs to a different version')
    return data


def row(kind, ref, content, **extra):
    return dict(entity_type=kind,ref=ref,content_id=content,semantic_program=public_items.opaque(content),**extra)


def offered_face(card,zone,ref,types):
    if 'level' in card:
        face=public_cards.describe(card,types)
    else:face=types[card['id']][int(card['upgraded'])]
    return dict(face,ref=ref,zone=zone,owner_ref='player')


def reward_face(card,ref,types,enchants):
    entity=offered_face(card,'reward',ref,types)
    if not enchants:return entity
    if len(enchants)!=1:
        raise MissingActionData('Multiple reward-card enchantments')
    key,amount=enchants[0]
    entity.update(enchantment=key,enchantment_amount=amount,enchantment_status='Normal')
    if key in ('ENCHANTMENT.GLAM','ENCHANTMENT.SPIRAL'):
        entity['replay_count']=entity.get('replay_count',0)+1
    return entity


def synthetic_selection(engine,frame,bindings,cards,combat_snapshot=None,room_inputs=None):
    sel=bindings.get('selection') or {}
    if 'new_cards' in sel:
        options=dict(sel['new_cards'])
    elif 'instances' in sel:
        if combat_snapshot is None:
            combat_snapshot=engine.public_combat_piles(len(frame['deck']),bindings.get('hand',()))
        options={i:o for i,o in enumerate(sel['instances']) if o['uid'] not in combat_snapshot['uid_refs']}
    else:
        return []
    if not options:return []
    index=decision_index(engine,frame,inputs=bindings,combat_snapshot=combat_snapshot)
    references={index.selection_by_option[i]:face for i,face in options.items()}
    result=[offered_face(references[r],'selection',r,cards) for r in index.selection_bank if r in references]
    if sel.get('kind')=='AddGeneratedRetainedToHand':
        for face in result:
            face['retain']=True
            face['keywords']=sorted(set(face['keywords'])|{'Retain'})
    if sel.get('kind')=='MonsterCurseSelect':
        facts=room_inputs if room_inputs is not None else engine.request('phase_inputs')
        counter=facts['knowledge_demon_curse']
        for face in result:
            if face['content_id']=='CARD.DISINTEGRATION' and counter is not None:
                face['stats']={**face['stats'],'DisintegrationPower':6+counter}
    return result


def phase_entities(engine,frame,*,bindings=None,combat_snapshot=None,room_inputs=None):
    """Return just the additional rows and offers relations in original enumeration order."""
    phase=frame['phase']
    if phase in ('map','combat','terminal'):
        return {'entities':[],'relations':[]}
    game,adapter=engine._card_profile()
    cards=public_cards.catalog(game,adapter)
    entities=[]; relations=[]
    if phase=='card_select':
        bindings=bindings if bindings is not None else engine.request('action_inputs')
        entities=synthetic_selection(engine,frame,bindings,cards,combat_snapshot,room_inputs)
    elif phase=='card_reward':
        facts=engine.request('phase_inputs') if room_inputs is None else room_inputs
        for action in frame['legal']:
            if isinstance(action,dict) and action.get('reward_card') is not None:
                index=action['reward_card']
                face=facts['open_reward_cards'][index]
                entities.append(reward_face(face,f"card:{len(frame['deck'])+index}",cards,face['enchants']))
            else:
                name='SACRIFICE' if action=='sacrifice_card_reward' else 'Skip'
                if name=='Skip' and action!={'reward_card':None}:
                    raise MissingActionData(f'Unknown open reward selection {action}')
                entities.append(row('reward_alternative','reward:alternative:'+name,name))
    elif phase=='bundle_select':
        facts=engine.request('phase_inputs') if room_inputs is None else room_inputs
        for action in frame['legal']:
            index=action['bundle']
            faces=[{k:v for k,v in cards[cid][0].items() if k in SELECTION_FIELDS}
                   for cid in facts['bundles'][index]]
            entities.append(row('bundle',f'bundle:{index}','bundle',cards=faces))
    elif phase=='crystal_sphere':
        s=frame['sphere']
        entities=[dict(entity_type='event_state',content_id='CRYSTAL_SPHERE',remaining_steps=s['remaining'])]
        entities.extend(dict(ref='tool:'+name,entity_type='tool',content_id=name) for name in ('Small','Big'))
        entities.extend(s['cells'])
    elif phase=='event':
        room_inputs=engine.request('phase_inputs') if room_inputs is None else room_inputs
        entities=event_rows(frame,room_inputs,event_catalog(game,adapter),public_items.catalog(game,adapter))
    elif phase in ('shop','rewards','rest_site','treasure'):
        items=public_items.offered(frame)
        named={r['ref']:r for r in items if 'ref' in r}
        rewards={g['index']:g['content'] for g in frame.get('rewards') or ()}
        if phase in ('shop','rewards') and room_inputs is None:room_inputs=engine.request('phase_inputs')
        used=set()
        next_card=len(frame['deck'])
        def card_offer(src,face,zone,enchants=()):
            nonlocal next_card
            ref=f'card:{next_card}';next_card+=1
            entity=reward_face(face,ref,cards,enchants) if zone=='reward' else offered_face(face,zone,ref,cards)
            entities.append(entity)
            relations.append(dict(source=src,target=ref,role='offers'))
        for i,action in enumerate(frame['legal']):
            if action=='buy_removal':
                ref=f'shop:{i}'
                entities.append(row('shop_item',ref,'MerchantCardRemovalEntry',price=room_inputs['shop'][str(i)]['price']))
                continue
            if not isinstance(action,dict):continue
            if 'rest' in action:
                entities.append(row('rest_option',f'rest:{i}',frame['rest_options'][action['rest']]))
            if 'chest_relic' in action:
                entities.append(named[f'treasure:{i}'])
            if 'alternative' in action:
                src=f"reward:{action['reward']}"
                ref=src+':alternative:'+action['alternative']
                entities.append(row('reward_alternative',ref,action['alternative']))
                relations.append(dict(source=src,target=ref,role='offers'))
                continue
            if 'reward' in action and action['reward'] not in used:
                n=action['reward'];used.add(n);ref=f'reward:{n}'; group=rewards[n]
                if ref in named:entities.append(named[ref])
                elif 'gold' in group:entities.append(row('reward',ref,'GoldReward',gold=group['gold']))
                elif 'cards' in group:
                    entities.append(row('reward',ref,'CardReward'))
                    enchants=room_inputs['reward_enchants'].get(str(n),())
                    for k,card in enumerate(group['cards']):card_offer(ref,card,'reward',enchants[k] if k<len(enchants) else ())
                elif 'special_card' in group:entities.append(row('reward',ref,'SpecialCardReward'))
                elif 'remove_cards' in group:entities.append(row('reward',ref,'CardRemovalReward'))
                else:raise MissingActionData(f'Unknown reward group {group}')
            if 'buy_card' in action or 'buy_relic' in action or 'buy_potion' in action:
                ref=f'shop:{i}'; offer=room_inputs['shop'][str(i)]
                out=dict(named[ref]) if ref in named else row('shop_item',ref,action['item'])
                out['price']=offer['price'];entities.append(out)
                if offer['card'] is not None:card_offer(ref,offer['card'],'shop')
    else:
        raise MissingActionData(f'Unsupported decision-specific entity phase {phase}')
    return {'entities':entities,'relations':relations}


def event_rows(frame,facts,catalog,items):
    options=frame.get('ancient_offers') or (['RELIC.'+r for r in frame['neow']] if frame.get('neow') else None)
    event= 'NEOW' if frame.get('neow') else re.sub(r'(?<=[a-z0-9])(?=[A-Z])','_',frame['event']).upper()
    details=facts.get('event',{})
    regular=details.get('options',())
    page=event+'.pages.INITIAL'
    if details.get('page',0)>0 and regular:
        page=regular[0]['key'].split('.options.')[0]
    stage=details.get('page',0)
    if stage and event=='SLIPPERY_BRIDGE':
        suffix=str(stage-1) if stage<=7 else 'LOOP'
        page=f'{event}.pages.HOLD_ON_{suffix}'
    elif stage and event == "ENDLESS_CONVEYOR":
        page = f"{event}.pages.GRAB_SOMETHING_OFF_THE_BELT"
    elif stage and event=='DOLL_ROOM':page=f'{event}.pages.TAKE_SOME_TIME'
    elif stage==1 and event=='ABYSSAL_BATHS':page=f'{event}.pages.IMMERSE'
    elif stage and event=='TRIAL':page=f'{event}.trialFormat'
    elif stage and event=='ABYSSAL_BATHS':
        # Updating this page tests the next linger's damage against the character's current HP.
        damage=next((dict(o['vars']).get('Damage') for o in regular if 'Damage' in dict(o['vars'])),stage+3)
        page=f'{event}.pages.'+('DEATH_WARNING' if frame['hp']<=damage-2 else 'LINGER'+str(min(stage-1,9)))
    elif stage and event=='COLOSSAL_FLOWER':page=f'{event}.pages.REACH_DEEPER_{stage}'
    baselines=catalog['baselines']['EVENT.'+event]
    templates=catalog['templates']
    rows=[dict(ref='current_event',entity_type='event',content_id='EVENT.'+event,page_key=page)]
    items_by_ref=defaultdict(list)
    for item in public_items.offered(frame):items_by_ref[item.get('owner_ref')].append(item)
    def variables(owner, keys, vals):
        shown=set()
        for template in keys:
            for key,value in vals.items():
                if key in shown or key not in templates.get(template,()):continue
                shown.add(key)
                if isinstance(value,(int,float)):
                    rows.append(dict(entity_type='displayed_variable',owner_ref=owner,content_id=key,amount=value,known=True))
                elif isinstance(value,str):
                    name=catalog['names'].get(value)
                    if not name and value in catalog['names'].values():name=value
                    if not name and value.endswith('.title'):
                        ids=[cid for cid in catalog['names'].values() if cid is not None and cid.split('.',1)[-1]==value[:-6]]
                        if len(ids)==1:name=ids[0]
                    if name: rows.append(dict(entity_type='displayed_variable',owner_ref=owner,content_id=key,names=name,known=True))
    # The event description receives just the variables actually attached to that LocString.
    position=0
    for i,action in enumerate(frame['legal']):
        if not isinstance(action,dict) or 'event' not in action:continue
        ref=f'option:{i}'
        if options is not None:
            relic=options[action['event']]
            entry=relic.removeprefix('RELIC.')
            key=f'{event}.pages.INITIAL.options.{entry}'
            desc=entry+'.eventDescription' if entry+'.eventDescription' in templates else entry+'.description'
            templates_used=[entry+'.title',desc]
            vals={**items[relic]['stats'],**catalog['relic_strings'].get(relic,{}),**baselines}
            if entry=='DUSTY_TOME':vals['AncientCard']=facts.get('dusty_card')
            if entry=='TOUCH_OF_OROBAS':
                replacements={'BURNING_BLOOD':'BLACK_BLOOD','RING_OF_THE_SNAKE':'RING_OF_THE_DRAKE',
                    'DIVINE_RIGHT':'DIVINE_DESTINY','BOUND_PHYLACTERY':'PHYLACTERY_UNBOUND',
                    'CRACKED_CORE':'INFUSED_CORE','SONG_BOW':'STORYTELLER'}
                original=next((r for r in frame['relics'] if r[6:] in replacements),None)
                if original:vals.update(StarterRelic=original,UpgradedRelic='RELIC.'+replacements[original[6:]])
            if entry=='ARCHAIC_TOOTH':
                replacements={'BASH':'BREAK','NEUTRALIZE':'SUPPRESS','UNLEASH':'PROTECTOR','FALLING_STAR':'METEOR_SHOWER',
                              'DUALCAST':'QUADCAST','FOOLISH_SHOT':'DIVINE_SHOT'}
                original=next((c for c in frame['deck'] if c['id'][5:] in replacements),None)
                if original and not original['upgraded']:vals.update(StarterCard=original['id'],AncientCard='CARD.'+replacements[original['id'][5:]])
        else:
            o=regular[position];position+=1;key=o['key']
            if stage and event=='SLIPPERY_BRIDGE' and o['id']=='hold_on':key=f'{page}.options.HOLD_ON_'+(str(stage) if stage<7 else 'LOOP')
            elif stage and event=='COLOSSAL_FLOWER':
                if stage>=2:key=f'{page}.options.'+('EXTRACT_INSTEAD' if o['id']=='extract' else 'POLLINOUS_CORE')
                else:key=f'{page}.options.'+(('EXTRACT_CURRENT_PRIZE_' if o['id']=='extract' else 'REACH_DEEPER_')+str(stage+1))
            elif stage and event=='DOLL_ROOM':
                doll={'doll_bingbong':'BING_BONG','doll_mr_struggles':'MR_STRUGGLES','doll_daughter':'DAUGHTER_OF_THE_WIND'}.get(o['id'])
                if doll:key=next((name for name,cid in catalog['names'].items() if cid=='RELIC.'+doll),o['label'])

            templates_used=[key+'.title',key+'.description']
            vals={**baselines,**dict(o['vars']),**dict(o['title_vars'])}
            if event=='THE_FUTURE_OF_POTIONS':vals={}  # The host receives primitive string arguments here.
            if event=='HUNGRY_FOR_MUSHROOMS':
                rid=items_by_ref[ref][0]['content_id'];entry=rid.removeprefix('RELIC.')
                desc=entry+'.eventDescription' if entry+'.eventDescription' in templates else entry+'.description'
                templates_used=[entry+'.title',desc]; vals={**items[rid]['stats'],**vals}
            for k,value in details.get('overrides',{}).items():
                if isinstance(value,list):value=float(Decimal(value[0])+Decimal(value[1]))
                vals[k]=value
        if not key:
            raise MissingActionData(f'No event presentation key for {event} page {stage} option {position}')
        rows.append(row('event_option',ref,key,enabled=True))
        rows.extend(items_by_ref[ref])
        variables(ref,templates_used,vals)
    return rows
