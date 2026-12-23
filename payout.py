"""Frozen ranking expansion and historical Quinté+ dividend replay."""
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

import set_model
from seven import BENCH, ROOT, ENGINES, stage_mass, generate
from joint import archive, prepare, ensemble, design
from train import read
from v5 import cards, actual, prior_predictions


def expand(nums, prefix, mass):
    """Add the runner giving the largest increase in covered five-set mass."""
    _,mask=set_model.sets(len(nums))
    pick=list(prefix)
    while len(pick)<min(12,len(nums)):
        outside=np.flatnonzero(~np.isin(nums,pick))
        extra=mask[:,outside]
        gains=extra.T@(mass*(extra.sum(axis=1)==1))
        pick.append(int(nums[outside[gains.argmax()]]))
    return pick


def rankings(frame,x,raw):
    if 'ranked' in frame:
        raise ValueError('Outcome in forecast data')
    stages=np.array(json.loads((BENCH/'joint-coefficients.json').read_text()))
    weights=json.loads((BENCH/'v5-weights.json').read_text())
    beta=np.array([weights[k] for k in set_model.NAMES])
    gate=json.loads((BENCH/'selector-weights.json').read_text())
    previous=prior_predictions(frame,raw,stages,gate)
    original=generate(frame,x,raw)
    groups=frame.groupby('key',sort=False)
    output={}
    for (key,f),card in zip(groups,cards(frame,x,raw),strict=True):
        nums=f.number.to_numpy(dtype=int)
        p=original[key]
        z=card[0][:,:3]
        strength=(z/z.std(axis=0,ddof=1).clip(min=.001))@[.65,.25,.10]
        v2=(p['v2']+[int(nums[i]) for i in np.argsort(-strength,kind='stable')
                     if nums[i] not in p['v2']])[:12]
        v3=expand(nums,p['v3'],stage_mass(card[0]@stages.T))
        selector=v3 if previous[key]['source']=='v3' else v2
        v5=expand(nums,p['v5'],softmax(set_model.features(*card)@beta))
        output[key]=dict(v2=v2,v3=v3,selector=selector,v5=v5)
        for engine,lst in output[key].items():
            if lst[:7]!=p[engine] or len(set(lst))!=len(lst) or len(lst)!=min(len(f),12):
                raise ValueError(key)
    return output


def dividends(rows,truth):
    prices={}
    for row in rows.itertuples():
        if row.miseBase!=200:
            raise ValueError('Unexpected unit')
        name=row.libelle
        order=tuple(map(int,row.combinaison.split('-')))
        if name.startswith('Ordre') or name=='Désordre':
            if order!=tuple(truth):
                raise ValueError((row.raceKey,order,truth))
        elif name=='Bonus 4sur5':
            if not set(order)<set(truth) or len(order)!=4:
                raise ValueError('Invalid bonus tuple')
        elif order!=tuple(truth[:len(order)]):
            raise ValueError('Invalid bonus')
        if name in prices and prices[name]!=row.dividende:
            raise ValueError('Ambiguous dividend')
        prices[name]=int(row.dividende)
    return prices


def settle(pick,truth,prices):
    # All amounts in euro cents. Every subset inherits the forecast order.
    size=len(pick)
    common=[i for i in pick if i in truth]
    five=int(len(common)==5)
    exact=int(common==truth)
    new='Bonus 4sur5' in prices
    outside=size-len(common)
    four=(comb(len(common),4) if new else int(set(truth[:4])<=set(pick)))*outside
    third=int(set(truth[:3])<=set(pick))
    eligible=outside if new else size-len(set(pick)&set(truth[:4]))
    three=third*comb(eligible,2)
    order_price=prices.get('Ordre + Tirelire',prices.get('Ordre',0))
    if exact and not order_price:
        raise ValueError('Unpriced exact hit')
    return dict(lines=comb(size,5),five=five,exact=exact,four=four,three=three,
                order=exact*order_price,unordered=(five-exact)*prices['Désordre'],
                bonus4=four*prices['Bonus 4sur5' if new else 'Bonus 4'],
                bonus3=three*prices['Bonus 3'])


def evaluate(d,output,prices):
    if len(output)!=1187 or set(output)!=set(d.key):
        raise ValueError('Wrong cohort')
    groups={k:g for k,g in prices.groupby('raceKey')}
    records=[]
    for key,f in d.groupby('key'):
        truth=actual(f)
        pay=dividends(groups[key],truth)
        for engine in ENGINES:
            ranking=output[key][engine]
            for k in range(5,13):
                ticket=ranking[:k]
                r=settle(ticket,truth,pay)
                records.append(dict(key=key,engine=engine,k=k,capped=int(len(ticket)<k),**r))
    detail=pd.DataFrame(records)
    detail['cost']=detail.lines*200
    detail['gross']=detail[['order','unordered','bonus4','bonus3']].sum(axis=1)
    detail['net']=detail.gross-detail.cost
    detail['positive']=(detail.net>0).astype(int)
    return detail


def summarize(detail):
    summary=detail.groupby(['engine','k'],sort=False).sum(numeric_only=True).reset_index()
    summary['roi']=100*summary.net/summary.cost
    return summary


if __name__=='__main__':
    data=archive().reset_index(drop=True)
    features=prepare(data)
    ensemble(data,features,ROOT)
    mask=data.year.between(2023,2026)&data.quinte
    cards_in=data.loc[mask,['key','number','discipline']]
    predictions=rankings(cards_in,features[mask],design(cards_in,features[mask],ROOT))
    (ROOT/'twelve.json').write_text(json.dumps(predictions))
    cols='raceKey typePari miseBase libelle dividende combinaison'
    payouts=pd.concat([p[p.typePari.eq('QUINTE_PLUS') & p.raceKey.isin(cards_in.key)]
                       for p in read('rapports',cols)])
    ledger=evaluate(data[mask],predictions,payouts)
    ledger.to_csv(ROOT/'ledger.csv',index=False)
    summarize(ledger).to_csv(ROOT/'summary.csv',index=False)
