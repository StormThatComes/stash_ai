"""Explicit validation controls kept out of the solver's training draft."""
from collections import defaultdict
from contextlib import closing
from itertools import combinations
import json

from .fragmentation_records import quality_record, person
from .identity_report import _select
from .inspection_runtime import check_cancelled, open_readonly


def selection(db, catalogue, groups):
    return {_select(db, catalogue.ns, None, member, catalogue.scope)[1]['id']: i
            for i, group in enumerate(groups) for member in group.members}


def queue(catalogue, groups):
    with closing(open_readonly(catalogue.config.database)) as db:
        owners = selection(db, catalogue, groups)
        sql, args = catalogue._members(db, physical=False)
        faces = db.execute('SELECT r.*,o.quality FROM (' + sql + ') r JOIN observations o ON r.id=o.id '
                           "WHERE r.kind='face' AND r.person IN (SELECT value FROM json_each(?)) "
                           'ORDER BY r.scene,r.scan,r.cue,r.id', (*args,json.dumps(list(owners))))
        rows = []
        last, first = {}, {}
        per_scene = defaultdict(int)
        for row in faces:
            check_cancelled()
            scene, cue = row['scene'], row['cue']
            group = owners[row['person']]
            if scene in groups[group].excluded_scenes or row['id'] in groups[group].exclude:
                continue
            q = quality_record(json.loads(row['quality']))
            if not q.get('pixels'):
                continue
            address = ((scene,cue,'face',row['seconds'],q['pixels']),q.get('kim'),1)
            item = (group,row['id'],address,json.loads(row['quality']).get('view_shot'))
            first.setdefault(group,item)
            if per_scene[scene] < 100:
                for other in last.get(row['scan'], {}).values():
                    delta = cue - other[2][0][1]
                    cut = item[3] is not None and other[3] is not None and item[3]!=other[3]
                    if other[0] != group and (delta == 0 or delta > 1 or cut):
                        rows.append(('Same cue' if not delta else 'Across cut' if cut else 'Return after gap', other, item))
                        per_scene[scene] += 1
                        if per_scene[scene]>=100:
                            break
            if row['scan'] not in last:
                last = {row['scan']: {}}
            last[row['scan']][group] = item
        rows.extend(('Across scenes',a,b) for a,b in combinations(first.values(),2)
                    if a[2][0][0] != b[2][0][0])
        return rows, owners


def show(builder, output):
    import tkinter as tk
    from tkinter import filedialog, ttk
    rows, owners = output
    window = tk.Toplevel(builder.window)
    window.title('Validation only · first 100 proposals per scene plus cross-scene controls')
    ttk.Label(window,text='Inspect both faces. Check lookalikes, reflections and shared backgrounds. '
              'Only confirm different people. Entire groups are held out.').pack()
    table = ttk.Treeview(window,columns=('Scenario','A · group / scene / cue','B · group / scene / cue','Confirmed'),
                         show='headings',selectmode='browse')
    for column in table['columns']:
        table.heading(column,text=column)
    table.pack(fill='both',expand=True)
    for i, (name,a,b) in enumerate(rows):
        table.insert('', 'end', iid=str(i), values=(name, *(f'{x[0]} / {x[2][0][0]} / {x[2][0][1]}' for x in (a,b)), ''))
    confirmed = set()

    def action(side):
        if table.selection():
            i = int(table.selection()[0])
            if side:
                builder.gallery.inspect_observation(rows[i][side][1])
            else:
                confirmed.symmetric_difference_update({i})
                table.set(str(i),'Confirmed','Different' if i in confirmed else '')

    def save():
        if not confirmed:
            return
        path = filedialog.asksaveasfilename(parent=window,defaultextension='.json')
        if path:
            held = {x[0] for i in confirmed for x in rows[i][1:]}
            with open(path,'w',encoding='utf8') as stream:
                json.dump(dict(pairs=[[x[2] for x in rows[i][1:]] for i in sorted(confirmed)],
                               excluded_members=sorted(person(p) for p,g in owners.items() if g in held)), stream)
    for side, label in enumerate(('Toggle different people','Inspect A','Inspect B')):
        ttk.Button(window,text=label,command=lambda s=side: action(s)).pack(side='left')
    ttk.Button(window,text='Save confirmed controls',command=save).pack(side='right')
