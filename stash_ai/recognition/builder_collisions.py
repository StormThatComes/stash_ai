"""List every co-present sample of a proposed goal without loading image blobs."""
from contextlib import closing
from itertools import groupby
import json

from .identity_report import _select
from .inspection_runtime import check_cancelled, open_readonly


def collisions(catalogue, group):
    with closing(open_readonly(catalogue.config.database)) as db:
        owners = {}
        for performer in group.members:
            _, row = _select(db,catalogue.ns,None,performer,catalogue.scope)
            owners[row['id']] = performer
        if len(owners)<2:
            return []
        members, args = catalogue._members(db,physical=True)
        rows = db.execute('SELECT * FROM ('+members+') WHERE person IN (SELECT value FROM json_each(?)) '
                          'ORDER BY length(scene),scene,scan,cue,person,kind,id',
                          (*args,json.dumps(list(owners))))
        excluded = set(group.exclude)
        output = []
        for _, items in groupby(rows,lambda r:(r['scan'],r['cue'])):
            check_cancelled()
            records = list(items)
            if len({r['person'] for r in records})<2:
                continue
            for r in records:
                output.append((r['scene'],r['cue'],r['seconds'],owners[r['person']],r['kind'],r['id'],
                               r['id'] in excluded or r['scene'] in group.excluded_scenes))
        return output


def show(builder, rows):
    import tkinter as tk
    from tkinter import ttk
    from functools import partial
    if not rows:
        builder.message.set('No shared cues or ownership warnings in this group.')
        return
    window = tk.Toplevel(builder.window)
    window.title('Shared cues · double-click a sample for its masked preview')
    ttk.Label(window,text='Review samples before merging. Warnings never change your labels.').pack(anchor='w')
    fields = ('Scene','Cue','Seconds','Performer','Sample','Goal','Review')
    table = ttk.Treeview(window,columns=fields,show='headings',selectmode='browse',height=16)
    scroll = ttk.Scrollbar(window,command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    scroll.pack(side='right',fill='y')
    table.pack(fill='both',expand=True)
    for name in fields:
        table.heading(name,text=name)
        table.column(name,width=100)
    table.column('Review',width=390)
    table.tag_configure('review',background='#ffedbd',foreground='#342300')
    for index,(scene,cue,seconds,performer,kind,oid,excluded,warning) in enumerate(rows):
        table.insert('', 'end', iid=str(index),values=(scene,cue,f'{seconds:.2f}',performer,kind,
                     'Excluded' if excluded else '',warning),tags=() if excluded else ('review',))
    def preview(_event):
        if table.selection():
            oid = rows[int(table.selection()[0])][5]
            gallery = builder.gallery
            gallery.zoom_worker.request(partial(builder.catalogue.zoom,oid,masks=True),gallery.zoom,gallery.failed)
    table.bind('<Double-Button-1>', preview)
    table.bind('<Return>', preview)
