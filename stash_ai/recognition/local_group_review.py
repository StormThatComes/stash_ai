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


def review_rows(catalogue):
    """Show provisional groups without adding them to the solver catalogue."""
    import json
    from .assignment_explanation import clean_counts
    from .body_identity import available
    from .inspection_policy import selection

    rows = [dict(r, state='accepted', reason=None, independent=None, clean=None,
                 missing=None) for r in local_groups(catalogue)]
    with closing(open_readonly(catalogue.config.database)) as db:
        if not available(db):
            return rows
        current,args = selection(catalogue.config,'body')
        # Project only the small support fields. Do not fetch masks or embeddings.
        sql = ("SELECT s.scene,o.id,o.cue,m.person,"
               "CASE WHEN json_valid(m.proof) THEN json_extract(m.proof,"
               "'$.reason','$.anonymous_fragment','$.independent_support','$.required_support',"
               "'$.contact_birth') END AS evidence "
               "FROM body_members m JOIN body_observations o ON o.id=m.observation "
               "JOIN scans s ON s.id=o.scan WHERE m.status='provisional' AND s.scope=? "
               "AND s.namespace=? AND s.status='complete' AND s.cursor=s.total AND "+current+
               " ORDER BY s.scene,o.cue,o.id")
        groups = {}
        for r in db.execute(sql,(catalogue.scope,catalogue.ns,*args)):
            check_cancelled()
            reason,fragment,total,minimum,proof = json.loads(r['evidence'] or '[null,null,null,null,null]')
            owner = fragment or r['person'] or r['id']
            key = (r['scene'],reason,owner)
            if key not in groups:
                counts = clean_counts(proof)
                groups[key] = dict(scene=r['scene'], person=owner, state='provisional',
                    reason=reason or 'unknown', independent=f'{total}/{minimum}' if type(total) is int and
                    type(minimum) is int else None, clean=counts.get('clean_support'),
                    missing=counts.get('missing_clean_support'), samples=0, example=r['id'], cues=[])
            group = groups[key]
            group['samples'] += 1
            group['cues'].append((r['cue'],r['id']))
        rows.extend(groups.values())
    return sorted(rows,key=lambda r:(len(r['scene']),r['scene'],r['state'],r['reason'] or '',r['person']))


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
    window.title('Body scenes without assignments' if zero else 'Local identities and provisional body groups')
    columns=(('scene','detected','collected','encoded','members','dominant','count','example') if zero else
             ('scene','state','reason','samples','independent','clean','missing','person'))
    note=('Only completed scans with retained body cues. Double-click to inspect a scene or example.' if zero else
          'Double-click a provisional group to select a cue. Clean and missing count independent witnesses outside contact.')
    ttk.Label(window,text=f'{len(rows)} rows. '+note,padding=8).pack(anchor='w')
    tree=ttk.Treeview(window,columns=columns,show='headings',selectmode='browse',height=20)
    bar=ttk.Scrollbar(window,command=tree.yview)
    tree.configure(yscrollcommand=bar.set)
    bar.pack(side='right',fill='y')
    tree.pack(fill='both',expand=True)
    for name in columns:
        tree.heading(name,text=name.replace('_',' ').capitalize())
        tree.column(name,width=280 if name in ('example','person','dominant','reason') else 100)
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
        def jump(address):
            reader=SceneReader(catalogue.config,row['scene'],scope=catalogue.scope)
            child=SceneInspector(tk.Toplevel(window),reader,'Scene '+row['scene'])
            if address:
                child.view_filters={'text':address,'kind':'body','scene':row['scene']}
        if zero:
            jump(row['example'])
        elif row['state']=='provisional':
            dialog=tk.Toplevel(window)
            dialog.title(f"Scene {row['scene']} · {row['reason']}")
            cues=ttk.Treeview(dialog,columns=('cue','observation'),show='headings',selectmode='browse')
            cues.heading('cue',text='Cue')
            cues.heading('observation',text='Body observation')
            cues.column('observation',width=330)
            bar=ttk.Scrollbar(dialog,command=cues.yview)
            cues.configure(yscrollcommand=bar.set)
            bar.pack(side='right',fill='y')
            cues.pack(fill='both',expand=True)
            for cue,address in row['cues']:
                cues.insert('', 'end', iid=address, values=(cue,address))
            def visit(event=None):
                if cues.selection():
                    jump(cues.selection()[0])
            cues.bind('<Double-1>',visit)
            cues.bind('<Return>',visit)
            ttk.Button(dialog,text='Inspect selected cue',command=visit).pack()
        else:
            reader=IdentityReader(catalogue.config,identity_id=row['person'],scope=catalogue.scope)
            Inspector(tk.Toplevel(window),reader,'Local identity '+row['person'],row['example'])
    tree.bind('<Double-1>',inspect)
    tree.bind('<Return>',inspect)
