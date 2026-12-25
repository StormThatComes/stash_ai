"""Read-only local groups and zero-assignment scene summaries for the builder."""
from collections import Counter
from contextlib import closing

from .inspection_runtime import open_readonly, check_cancelled


def local_groups(catalogue):
    with closing(open_readonly(catalogue.config.database)) as db:
        members, args = catalogue._members(db,physical=True)
        return [dict(row) for row in db.execute(
            "SELECT r.scene,r.person,count(*) AS samples,min(r.id) AS example FROM ("+members+") r "
            "JOIN people p ON p.id=r.person WHERE (p.performer IS NULL OR p.performer='') "
            "AND p.scope=? AND p.namespace=? AND NOT EXISTS (SELECT 1 FROM identity_merges WHERE source=p.id) "
            "GROUP BY r.scene,r.person ORDER BY length(r.scene),r.scene,r.person",
            (*args,catalogue.scope,catalogue.ns))]


def zero_scenes(catalogue):
    """Distinguish no body detections, no usable input and no accepted body owner."""
    from .body_reports import observation_contract
    from .inspection_policy import selection
    from .body_diagnostics import display_sql, register
    from .scene_inspection import _reason
    config = catalogue.config
    with closing(open_readonly(config.database)) as db:
        active = observation_contract(db,config)
        if active is None:
            return []
        register(db)
        current,args = selection(config,'face')
        rejection, reason = display_sql('o.rejected',_reason('m.proof'))
        sql = ("SELECT s.scene,o.id,o.rejected,o.embedding IS NOT NULL AS vector,"
               "m.status,m.person,COALESCE("+rejection+","+reason+") AS why "
               "FROM scans s LEFT JOIN body_observations o ON o.scan=s.id AND o.contract=? "
               "LEFT JOIN body_members m ON m.observation=o.id "
               "WHERE s.scope=? AND s.namespace=? AND s.status='complete' AND s.cursor=s.total AND "+current+
               " AND EXISTS (SELECT 1 FROM body_cues bc WHERE bc.scan=s.id AND bc.contract=?) "
               "ORDER BY length(s.scene),s.scene,o.cue,o.id")
        from itertools import groupby
        result=[]
        for scene, rows in groupby(db.execute(sql,(active,catalogue.scope,catalogue.ns,*args,active)),
                                   key=lambda row:row['scene']):
            check_cancelled()
            detected=collected=encoded=members=0
            counts=Counter()
            example={}
            for row in rows:
                if row['id'] is None:
                    continue
                detected+=1
                collected+=int(row['rejected'] is None)
                encoded+=int(row['rejected'] is None and row['vector'])
                members+=int(row['status']=='accepted' and row['person'] is not None)
                counts[row['why']]+=1
                example.setdefault(row['why'],row['id'])
            if not members:
                top=counts.most_common(1)[0][0] if counts else 'no_body_detection'
                result.append(dict(scene=scene,detected=detected,collected=collected,encoded=encoded,members=members,
                    dominant=top,count=counts[top],example=example.get(top)))
        return result


def show(builder, rows, zero):
    import tkinter as tk
    from tkinter import ttk
    from .scene_inspection import SceneReader
    from .scene_window import SceneInspector
    from .identity_window import Inspector
    from .identity_inspection import IdentityReader

    catalogue=builder.catalogue
    window=tk.Toplevel(builder.window)
    window.title('Body scenes without assignments' if zero else 'Unpublished local identities')
    columns=(('scene','detected','collected','encoded','members','dominant','count','example') if zero else
             ('scene','person','samples','example'))
    note=('Only completed scans with retained body cues. Double-click to inspect a scene or example.' if zero else
          'Local IDs are for review only. Solver targets require Stash performer IDs. Double-click to inspect.')
    ttk.Label(window,text=f'{len(rows)} rows. '+note,padding=8).pack(anchor='w')
    tree=ttk.Treeview(window,columns=columns,show='headings',selectmode='browse',height=20)
    bar=ttk.Scrollbar(window,command=tree.yview)
    tree.configure(yscrollcommand=bar.set)
    bar.pack(side='right',fill='y')
    tree.pack(fill='both',expand=True)
    for name in columns:
        tree.heading(name,text=name.replace('_',' ').capitalize())
        tree.column(name,width=295 if name in ('example','person','dominant') else 85)
    nav=ttk.Frame(window)
    nav.pack(side='bottom',fill='x',before=tree)
    page=0
    def render(offset):
        nonlocal page
        page=offset
        tree.delete(*tree.get_children())
        for i,row in enumerate(rows[page:page+200],page):
            tree.insert('','end',iid=str(i),values=[row[k] if row[k] is not None else '—' for k in columns])
        previous.configure(state='normal' if page else 'disabled')
        following.configure(state='normal' if page+200<len(rows) else 'disabled')
    previous=ttk.Button(nav,text='Previous',command=lambda:render(page-200))
    following=ttk.Button(nav,text='Next',command=lambda:render(page+200))
    previous.pack(side='left')
    following.pack(side='left')
    render(0)

    def inspect(event):
        if not tree.selection():
            return
        row=rows[int(tree.selection()[0])]
        if zero:
            reader=SceneReader(catalogue.config,row['scene'],scope=catalogue.scope)
            child=SceneInspector(tk.Toplevel(window),reader,'Scene '+row['scene'])
            if row['example']:
                child.view_filters={'text':row['example'],'kind':'body','scene':row['scene']}
        else:
            reader=IdentityReader(catalogue.config,identity_id=row['person'],scope=catalogue.scope)
            Inspector(tk.Toplevel(window),reader,'Local identity '+row['person'],row['example'])
    tree.bind('<Double-1>',inspect)
    tree.bind('<Return>',inspect)
