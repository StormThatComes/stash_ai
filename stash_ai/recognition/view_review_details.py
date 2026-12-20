"""Read-only VTT group drill-down. Never use historical IDs for assignment."""
import json

from .database import encoded


def coverage(total, limit, *, available=True):
    return dict(version=1, total=total, shown=min(limit,total), omitted=max(0,total-limit),
                status='memory_budget' if not available else 'truncated' if total>limit else
                       'empty' if total==0 else 'complete')


def first_conflict(db, people):
    from .body_identity import available
    if not available(db):
        return None
    ids = encoded(list(people))
    common = ("FROM body_members m JOIN body_observations b ON m.observation=b.id "
              "WHERE m.status='accepted' AND m.person IN (SELECT value FROM json_each(?)) "
              "AND json_extract(m.proof,'$.reason') IS NOT 'contact_face_attachment'")
    row = db.execute("WITH bodies AS (SELECT m.person,b.scan,b.cue,b.id,b.face,"
             "json_extract(m.proof,'$.contact_correction.original_face') AS corrected "+common+"), "
             "faces AS (SELECT m.person,f.scan,f.cue,f.id FROM members m JOIN observations f ON f.id=m.observation "
             "WHERE f.rejected IS NULL AND m.person IN (SELECT value FROM json_each(?))) "
             "SELECT b.id,f.id,b.scan,b.cue FROM bodies b JOIN faces f USING(scan,cue) "
             "WHERE b.person<>f.person AND (b.face IS NOT f.id OR b.corrected=f.id) UNION ALL "
             "SELECT b.id,f.id,b.scan,b.cue FROM bodies b JOIN bodies f USING(scan,cue) "
             "WHERE b.person<f.person ORDER BY 3,4,1,2 LIMIT 1",(ids,ids)).fetchone()
    return row[:2] if row else None


def load(db, people, rival_ids, config):
    from .view_plan_review import checks
    ids = encoded(list(people))
    events, samples = [], []
    for payload, in db.execute("SELECT payload FROM candidates WHERE person IN (SELECT value FROM json_each(?)) "
                     "AND json_valid(payload) AND json_type(payload,'$.final_view_review')='array' ORDER BY id",(ids,)):
        record = json.loads(payload)
        totals = record.get('final_view_coverage') or {}
        for step in record['final_view_review']:
            pair = step.get('frozen_pair') or {}
            best = pair.get('best_rejected') or {}
            phase = 'Run simulation' if step.get('simulated') else 'Run'
            label = f"{phase} · {step['reason']}"
            if best:
                label += f" · mean {best.get('mean')} · floor {best.get('internal_floor')}"
            events.append(label)
            samples.extend(('Original pair',key) for key in pair.get('witnesses',()))
            samples.extend(('Best rejected',key) for key in best.get('witnesses',()))
        if totals:
            events.append(f"History · {totals['shown']} shown · {totals['omitted']} omitted")
    if not events:
        events.append('Run · no retained history')
    samples.extend(('Rival comparison',key) for key in rival_ids)
    samples.extend(('Body conflict',key) for key in first_conflict(db,people) or ())
    locations = []
    for kind,oid in dict.fromkeys(samples):
        for table in ('observations','body_observations'):
            if table=='body_observations' and not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='body_observations'").fetchone():
                continue
            row = db.execute(f'SELECT s.scene,o.cue FROM {table} o JOIN scans s ON o.scan=s.id WHERE o.id=?',(oid,)).fetchone()
            if row:
                locations.append((kind,oid,*row))
                break
        else:
            locations.append((kind,None,'Unavailable','—'))
    return dict(history=events,live=checks(db,config,people)['observed'],samples=locations)


def show(builder,entry):
    from contextlib import closing
    from .inspection_runtime import open_readonly
    import tkinter as tk
    from tkinter import ttk

    def read():
        with closing(open_readonly(builder.catalogue.config.database)) as db:
            return load(db,entry['ids'],entry['rival_ids'],builder.catalogue.config)

    def ready(result):
        top=tk.Toplevel(builder.window)
        top.title('VTT evidence · double-click a witness to inspect')
        history=tk.Listbox(top,width=100,height=8)
        history.pack(fill='both',expand=True)
        for label in result['history']:
            history.insert('end',label)
        ttk.Label(top,text='Live checks · '+(', '.join(result['live']) or 'No observed barrier')).pack(anchor='w')
        ttk.Label(top,text='Simulated subset · '+(entry['blocker'] or 'Candidate only')).pack(anchor='w')
        table=ttk.Treeview(top,columns=('Evidence','Scene','Cue'),show='headings',selectmode='browse')
        for field in table['columns']:
            table.heading(field,text=field)
        table.pack(fill='both',expand=True)
        for i,(kind,oid,scene,cue) in enumerate(result['samples']):
            table.insert('','end',iid=str(i),values=(kind,scene,cue))
        if not result['samples']:
            ttk.Label(top,text='No retained witness locations').pack()

        def inspect(event):
            if table.selection():
                oid=result['samples'][int(table.selection()[0])][1]
                if oid:
                    builder.gallery.inspect_observation(oid)
        table.bind('<Double-Button-1>',inspect)
    builder.group_worker.request(read,ready,lambda error:builder.message.set(str(error)))
