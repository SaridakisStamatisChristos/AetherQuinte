"""Cross-check every played line against published winning combinations."""
from payout import ROOT, ENGINES, read, json, pd, combinations


def check():
    tickets=json.loads((ROOT/'twelve.json').read_text())
    ledger=pd.read_csv(ROOT/'ledger.csv').set_index(['key','engine','k'])
    rows=pd.concat([p[p.raceKey.isin(tickets)&p.typePari.eq('QUINTE_PLUS')]
                    for p in read('rapports','raceKey typePari libelle combinaison dividendePourUnEuro')])
    count=0
    for key,group in rows.groupby('raceKey'):
        payments={}
        for r in group.itertuples():
            seq=tuple(map(int,r.combinaison.split('-')))
            value=2*int(r.dividendePourUnEuro)
            if r.libelle=='Désordre':
                truth=seq
            payments[r.libelle]=value
        modern=key[:10]>='2023-11-04'
        for engine in ENGINES:
            rank=tickets[key][engine]
            pos={v:i+1 for i,v in enumerate(truth)}
            ranks=[pos.get(v,6) for v in rank]
            amount=0
            lines=0
            for k in range(5,13):
                if k<=len(rank):
                    for prefix in combinations(ranks[:k-1],4):
                        row=prefix+(ranks[k-1],)
                        lines+=1
                        if row==(1,2,3,4,5):
                            amount+=max(payments.get('Ordre',0),payments.get('Ordre + Tirelire',0))
                        elif 6 not in row:
                            amount+=payments['Désordre']
                        elif modern and row.count(6)==1:
                            amount+=payments['Bonus 4sur5']
                        elif not modern and {1,2,3,4}.issubset(row):
                            amount+=payments['Bonus 4']
                        elif {1,2,3}.issubset(row) and 4 not in row:
                            amount+=payments['Bonus 3']
                record=ledger.loc[(key,engine,k)]
                assert amount==record.gross and lines*200==record.cost,(key,engine,k,amount,record.gross)
                count+=lines
    print(count,'lines verified')


if __name__=='__main__':
    check()
