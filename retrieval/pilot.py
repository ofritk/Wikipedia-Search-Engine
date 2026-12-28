"""Small local correctness baseline. The corpus is the first N rows."""
import argparse, math, sqlite3, time, tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .tokenizer import tokens

def build(path, db, limit):
    import pyarrow.parquet as pq
    source = pq.ParquetFile(path)
    n = min(source.metadata.num_rows, limit)
    if n < 1:
        raise ValueError("Empty sample")
    db.executescript("""
    CREATE TABLE docs(id INTEGER PRIMARY KEY, title TEXT, length INTEGER, norm REAL);
    CREATE TABLE body(term TEXT, id INTEGER, tf INTEGER);
    CREATE TABLE title(term TEXT, id INTEGER);
    CREATE TABLE anchor(term TEXT, id INTEGER, PRIMARY KEY(term,id)) WITHOUT ROWID;
    """)
    # Only targets with a known title can appear in pilot results.
    known=set()
    for batch in source.iter_batches(columns=['id'],batch_size=1024):
        known.update(batch.column(0).slice(0,n-len(known)).to_pylist())
        if len(known)>=n: break
    if len(known)!=n or None in known: raise ValueError("Invalid IDs")
    count=0
    for batch in source.iter_batches(columns=['id','title','text','anchor_text'],batch_size=64):
        for row in batch.slice(0,n-count).to_pylist():
            doc=row['id']
            tf=Counter(tokens(row['text']))
            db.execute('INSERT INTO docs VALUES(?,?,?,0)',(doc,row['title'],sum(tf.values())))
            db.executemany('INSERT INTO body VALUES(?,?,?)',((t,doc,f) for t,f in tf.items()))
            db.executemany('INSERT INTO title VALUES(?,?)',((t,doc) for t in set(tokens(row['title']))))
            pairs={(t,a['id']) for a in row['anchor_text'] or [] if a and a['id'] in known for t in tokens(a['text'])}
            db.executemany('INSERT OR IGNORE INTO anchor VALUES(?,?)',pairs)
            count+=1
        print('Indexed',count,'/',n,flush=True)
        if count==n: break
    print('Computing document norms...',flush=True)
    db.executescript("""
    CREATE UNIQUE INDEX body_idx ON body(term,id);
    CREATE UNIQUE INDEX title_idx ON title(term,id);
    CREATE TABLE stats(term TEXT PRIMARY KEY, df INTEGER, idf REAL);
    """)
    db.create_function('idf',1,lambda df: math.log(n/df))
    db.execute('INSERT INTO stats SELECT term,count(*),idf(count(*)) FROM body GROUP BY term')
    norms=defaultdict(float)
    for doc,w in db.execute('SELECT id,tf*idf FROM body JOIN stats USING(term)'):
        norms[doc]+=w*w
    db.executemany('UPDATE docs SET norm=? WHERE id=?',((math.sqrt(v),k) for k,v in norms.items()))
    db.commit()
    if db.execute('PRAGMA quick_check').fetchone()[0]!='ok': raise RuntimeError('DB check failed')

def search(db,field,query):
    if field not in ('body','title','anchor'): raise ValueError(field)
    scores=defaultdict(float)
    q2=0
    for t,f in Counter(tokens(query)).items():
        if field=='body':
            stat=db.execute('SELECT idf FROM stats WHERE term=?',(t,)).fetchone()
            if not stat or not stat[0]: continue
            idf=stat[0]
            q2+=(f*idf)**2
            for d,tf,norm in db.execute('SELECT id,tf,norm FROM body JOIN docs USING(id) WHERE term=?',(t,)):
                scores[d]+=tf*f*idf**2/norm
        else:
            for d, in db.execute(f'SELECT id FROM {field} WHERE term=?',(t,)):
                scores[d]+=1
    if q2:
        scores={d:v/math.sqrt(q2) for d,v in scores.items()}
    order=sorted(scores,key=lambda d:(-scores[d],d))
    if field=='body': order=order[:100]
    return [(str(d),db.execute('SELECT title FROM docs WHERE id=?',(d,)).fetchone()[0]) for d in order]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--limit',type=int,default=1000)
    args=p.parse_args()
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        path=Path(tmp)/'pilot.sqlite'
        db=sqlite3.connect(path)
        build(args.source,db,args.limit)
        for field in ['body','title','anchor']:
            size=db.execute(f'SELECT count(*) FROM {field}').fetchone()[0]
            if not size: raise ValueError('Empty '+field)
            print(field,'postings:',size)
            term=db.execute(f'SELECT term FROM {field} GROUP BY term HAVING count(*) < (SELECT count(*) FROM docs) ORDER BY count(*) DESC, term LIMIT 1').fetchone()[0]
            hits=search(db,field,term)
            assert hits and hits==search(db,field,term+' '+term)
            print(field,term,len(hits),hits[:3])
        db.close()
        path.replace('pilot.sqlite')
    print('PASS pilot | seconds:',round(time.monotonic()-start,2))
