"""Expose native buffered card-selection context and its routing revisions."""
from .training_actions import MissingActionData, required


def _combat_selector(chooser):
    """Recover the selector/prompt pair used by public-state-v7 from the live combat rule."""
    source = chooser.get('source_card')
    kind = chooser['kind']
    if kind == 'ForegoneConclusionFromDraw':
        # The power opens this prompt before the next hand draw, after its card has resolved.
        return 'FromCombatPile', 'FOREGONE_CONCLUSION_POWER.selectionScreenPrompt'
    if source == 'HOLOGRAM':
        return 'FromCombatPile', 'HOLOGRAM.selectionScreenPrompt'
    if source == 'CLEANSE':
        return 'FromCombatPile', 'TO_EXHAUST'
    if source in ('THINKING_AHEAD', 'HEIRLOOM_HAMMER') or (
            kind == 'PutBack' and source in ('GLIMMER', 'PHOTON_CUT')) or (
            kind == 'CloneChosenCardNextTurn' and source == 'NIGHTMARE'):
        return 'FromHand', f'{source}.selectionScreenPrompt'
    if kind == 'PutBack' and source in ('HEADBUTT','WAH_KI','COSMIC_INDIFFERENCE'):
        return 'FromCombatPile', None
    if kind in ('DiscardFromHand','DiscardFromHandAndDraw'):
        return 'FromHandForDiscard', 'TO_DISCARD'
    if kind == 'ExhaustFromHand':
        if source is None and chooser.get('minimum', 0) == 0:
            return 'FromHand', None
        return 'FromHand', 'TO_EXHAUST'
    if kind in ('EntropyTransformFromHand','TransformInHandToMinionStrike','TransformInHandToMinionSacrifice'):
        return 'FromHand', 'TO_TRANSFORM'
    if kind in ('TransformDrawCardsToMinionDiveBomb','TransformDrawCardToSoul'):
        return 'FromCombatPile', 'TO_TRANSFORM'
    if kind in ('UpgradeInHand',):
        return 'FromHandForUpgrade', 'TO_UPGRADE'
    if kind in ('ApplyRetainInHand','ApplySlyInHand','ApplyEtherealInHand','AutoPlaySkillFromHand','MakeFreeInHand','TransfigureCardInHand','RetainAtTurnEnd','PaelsToothStash'):
        return 'FromHand', None
    if kind in ('AddFromDrawByType','AddFromDiscardToHand','AddFromDrawToHand','AddFromDiscardFree'):
        return 'FromCombatPile', None
    if kind in ('AddGeneratedFreeToHand','AddGeneratedRetainedToHand','AddGeneratedToHand','MonsterCurseSelect'):
        return 'FromChooseACardScreen', None
    raise MissingActionData(f'Unmapped native card-selection prompt for {(kind,source)}')


def _metadata(method, prompt):
    if prompt == 'HOLOGRAM.selectionScreenPrompt':
        return 'discard_pile','move','hand'
    ops = {'FromHandForDiscard':'discard','FromHandForUpgrade':'upgrade','FromDeckForUpgrade':'upgrade',
           'FromDeckForEnchantment':'enchant','FromDeckForTransformation':'transform','FromDeckForRemoval':'remove'}
    prompts = {'TO_TRANSFORM':'transform','TO_EXHAUST':'exhaust','TO_REMOVE':'remove',
               'TO_ENCHANT':'enchant','TO_DISCARD':'discard','TO_UPGRADE':'upgrade','CHOOSE_CARD_UPGRADE_HEADER':'upgrade'}
    operation = prompts.get(prompt, ops.get(method, 'unknown'))
    source = 'hand' if 'FromHand' in method else 'deck' if 'FromDeck' in method else 'unknown'
    dest = {'discard':'discard_pile','exhaust':'exhaust_pile','remove':'removed',
            'upgrade':source,'enchant':source,'transform':source}.get(operation,'unknown')
    return source,operation,dest


def selection_context(frame, index, inputs):
    if frame['phase'] != 'card_select':
        return None
    chooser = inputs.get('selection')
    if not chooser or index.selection_bank is None:
        raise MissingActionData('Missing buffered selector or its decoder bank')
    if 'instances' in chooser:
        method, prompt = _combat_selector(chooser)
    else:
        method, prompt = required(chooser,'method','native deck selector'),None
    source, operation, destination = _metadata(method,prompt)
    count = len(index.selection_bank)
    maximum = min(count,required(chooser,'maximum','selection maximum'))
    minimum = min(maximum,required(chooser,'minimum','selection minimum'))
    # FromChooseACardScreen selectors may proceed immediately when a zero-pick
    # action is available even though resolving any individual offer takes one card.
    if chooser.get('kind') == 'AddGeneratedFreeToHand' or chooser.get('source_card')=='QUASAR':
        minimum = 0
    picked = [required(index.selection_by_option, i, 'selected option reference') for i in
              required(chooser,'picked','current buffered selection')]
    if len(set(picked)) != len(picked) or len(picked)>maximum:
        raise MissingActionData('Inconsistent reference prefix for buffered selection')
    return dict(mode='buffered',source=source,operation=operation,destination=destination,
                known_masks=dict(operation=operation!='unknown',source=source!='unknown',
                                 destination=destination!='unknown',order_matters=False),
                order_matters=True,min_total=minimum,max_total=maximum,selected_count=len(picked),
                selected_refs=picked,remaining_required=max(0,minimum-len(picked)),repetition_allowed=False,
                can_skip=False,can_finish='confirm' in frame['legal'],can_cancel='cancel' in frame['legal'])


def routing_fields(episode_id, decision_id, state_version, context):
    """Derive stable bank/base identity for the chooser and version each sequential pick."""
    if context is None:
        return dict(selection_id=None, selection_revision=None, base_public_version=state_version,
                    action_bank_version=decision_id)
    revision = context['selected_count']
    base = state_version - revision
    if base < 0:
        raise ValueError('Selection began before the episode')
    ref = f'{episode_id}:select:{base}'
    return dict(selection_id=ref, selection_revision=revision, base_public_version=base, action_bank_version=ref)
