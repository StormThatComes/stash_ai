"""Reversible group alternatives over the same frozen edges used for recognition."""
from contextlib import closing
from itertools import combinations

from .inspection_runtime import check_cancelled, open_readonly


def variants(people, edges, threshold, *, limit=128, audit=None):
    """Enumerate maximal complete sets and intersections. Never return partial search results."""
    vertices = set(people)
    def report(status, checked=0, omitted=None):
        if audit is not None:
            audit.update(version=1,status=status,vertices=len(vertices),checked=checked,omitted=omitted)
    if not edges.available or len(vertices)>32 or len(vertices)<3:
        report('memory_budget' if not edges.available else 'vertex_limit' if len(vertices)>32 else 'empty')
        return ()
    adjacency = {a:{b for b in vertices if a!=b and edges.score(a,b)>=threshold} for a in vertices}
    found = set()
    budget = min(limit, edges.limit//max(1,len(vertices)))
    def search(group, remaining, skipped):
        check_cancelled()
        if len(found)>budget:
            return
        if not remaining and not skipped and len(group)>=2:
            found.add(tuple(sorted(group)))
        if not remaining:
            return
        pivot = min(remaining|skipped, key=lambda a:(-len(remaining & adjacency[a]),a))
        for a in sorted(remaining - adjacency[pivot]):
            search(group|{a}, remaining & adjacency[a], skipped & adjacency[a])
            remaining.remove(a)
            skipped.add(a)
    search(set(), set(vertices), set())
    if not found or len(found)>budget:
        report(('proposal_limit' if budget==limit else 'memory_budget') if found else 'empty',len(found))
        return ()
    overlaps=set()
    for x,y in combinations(sorted(found),2):
        common = tuple(sorted(set(x)&set(y)))
        if len(common)>=2:
            overlaps.add(common)
        if len(found)+len(overlaps)>budget:
            report('proposal_limit' if budget==limit else 'memory_budget',len(found)+len(overlaps))
            return ()
    report('complete',len(found)+len(overlaps),0)
    return [(g, 'shared' if g in overlaps else 'complete')
            for g in sorted(found | overlaps,key=lambda g:(-len(g),g))]


def evaluate(people, edges, threshold, decide, *, audit=None):
    for group, kind in variants(people, edges, threshold,audit=audit):
        # Even a shared core competes against both of the original alternatives.
        check_cancelled()
        plan = decide(group, True, parent=people)
        rival = plan['nearest_rival']
        other = rival['rival'] if rival else None
        links = sum(edges.score(p,other)>=threshold for p in group) if rival else 0
        yield dict(people=group, kind=kind, rival=other, links=links,
                   rival_ids=tuple((rival or {}).get('medoids',())),
                   score=min(edges.floors(group).values()), gap=rival['gap'] if rival else None,
                   blocker=plan['blocker'])


class Results(list):
    def __init__(self):
        super().__init__()
        self.searches = []
        self.omitted = 0


def preview(catalogue, selected):
    from . import global_views
    from .scanning import scan_identity
    from .view_plan_review import checks
    from .reference_usage import ReferenceUsage
    from .pose_policy import restricted
    cfg = catalogue.config
    grouping = cfg.data['clustering']
    if not grouping['anchor_view_matching'] or not restricted(grouping):
        raise ValueError('This profile does not use confirmed view matching.')
    with closing(open_readonly(cfg.database)) as db:
        sql, params = catalogue._performers('')
        names = {p:str(label) for p,label in db.execute(sql,params)}
        focus = {p for p,label in names.items() if label in selected}
        if not focus:
            raise ValueError('Select a current performer portrait first.')
        views = global_views.catalogue(db, cfg, catalogue.scope, catalogue.ns,
            usage=ReferenceUsage(grouping['max_reference_bytes']), complete=True,
            scan_policy=scan_identity(cfg,catalogue.ns))
        result=Results()
        def collect(entry):
            members = entry['people']
            if not focus.intersection(members) or not set(members)<=names.keys():
                return
            if len(result)>=128:
                result.omitted+=1
                return
            flags = checks(db,cfg,members)['observed']
            result.append(dict(entry,ids=tuple(members),people=tuple(names[p] for p in members),
                rival=names.get(entry['rival'],'unlisted' if entry['rival'] else '—'), flags=flags))
        collect.searches = result.searches
        global_views.consolidation_plan(db, views, cfg, focus=focus, preview=collect)
        return result


def show(builder, rows):
    import tkinter as tk
    from tkinter import ttk
    from collections import Counter
    issues = Counter(r['status'] for r in getattr(rows,'searches',()) if r['status'] not in ('complete','empty'))
    omitted = getattr(rows,'omitted',0)
    note = f'{len(rows)} displayed · {omitted} omitted' + ''.join(f' · {k} ({v})' for k,v in issues.items())
    if not rows:
        builder.message.set(note if issues else 'No complete alternatives found for these portraits.')
        return
    window = tk.Toplevel(builder.window)
    window.title('Review VTT group alternatives')
    window.geometry('890x420')
    ttk.Label(window, text='Review only. Every pair has direct view support. Adding a group edits the draft only.',
              padding=8).pack(anchor='w')
    ttk.Label(window,text=note).pack(anchor='w')
    fields = ('Variant','Performers','Floor','Rival','Links','Gap','Review')
    tree = ttk.Treeview(window, columns=fields, show='headings', selectmode='browse')
    for col,w in zip(fields, (90,240,64,78,58,66,192)):
        tree.heading(col,text=col)
        tree.column(col,width=w,stretch=col in ('Performers','Review'))
    scroll = ttk.Scrollbar(window,command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    bottom = ttk.Frame(window, padding=8)
    bottom.pack(side='bottom',fill='x')
    scroll.pack(side='right',fill='y')
    tree.pack(fill='both',expand=True)
    for i,r in enumerate(rows):
        flags = [code for code in [r['blocker'],*r['flags']] if code]
        tree.insert('', 'end', iid=str(i), values=(r['kind'],', '.join(r['people']),format(r['score'],'.3f'),
                    r['rival'],f"{r['links']}/{len(r['people'])}",format(r['gap'],'.3f') if r['gap'] is not None else '—',
                    ', '.join(flags) or 'Review'))
    details = ttk.Label(bottom, wraplength=600)
    details.pack(side='left')
    def select(event=None):
        if not tree.selection():
            return
        r = rows[int(tree.selection()[0])]
        details.configure(text=', '.join(r['people'])+'   ·   '+', '.join(r['flags']))
        add.state(['disabled'] if issues or omitted or {'body_copresence','face_copresence','missing_owner','shared_mapping'}
                  .intersection(r['flags']) else ['!disabled'])
    def use():
        if tree.selection():
            members = rows[int(tree.selection()[0])]['people']
            builder.edit(lambda: builder.add_merge(list(members)))
    def evidence(event=None):
        from .view_review_details import show as drill
        if tree.selection():
            drill(builder,rows[int(tree.selection()[0])])
    tree.bind('<Double-Button-1>', evidence)
    ttk.Button(bottom,text='Evidence…',command=evidence).pack(side='right')
    add = ttk.Button(bottom,text='Add to draft', command=use)
    add.pack(side='right')
    add.state(['disabled'])
    tree.bind('<<TreeviewSelect>>', select)
