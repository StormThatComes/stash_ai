"""Native, read-only desktop inspector. All database work runs off the Tk thread."""
import gc
import json
import tkinter as tk
from tkinter import ttk
from functools import partial

from .identity_inspection import IdentityReader, PAGE_SIZE
from .inspection_advice import describe as describe_advice
from .inspection_clipboard import CopyObservationIDs
from .inspection_images import InspectorImages as ImagePair
from .inspection_runtime import Worker, Cache, stamp, local, check_cancelled
from .inspection_visual import Visual
from .inspection_diagnostic_window import Diagnostics
from .sharpness_details import gate_summary


def describe(trace):
    lines = [f"{trace['status'].capitalize()} · {trace['role']} · {trace['evidence_status'].replace('_', ' ')}"]
    if not trace['decisions']:
        lines.append('No accepted identity membership is recorded.' if trace['status']=='unassigned' else
                     'Membership is recorded. No accepted decision explaining it was retained.')
    for decision in trace['decisions']:
        lines.extend(('', decision['summary'], f"Reason: {decision['reason']}"))
        for check in decision.get('bank_checks', ()):
            lines.append(f"[{check['status'].upper()}] {check['label']} · {check['value']} · {check['note']}")
        if decision.get('contact_confirmation') or decision['reason'] == 'unconfirmed_contact_face':
            from .contact_diagnostics import describe as describe_contact
            lines.extend(describe_contact(decision.get('contact_confirmation')))
        if decision.get('reference_role'):
            lines.append('Recorded reference role: ' + decision['reference_role'])
        metrics = decision['metrics']
        for key, value in metrics.items():
            label = key.replace('_', ' ').capitalize()
            lines.append(f'{label}: {value:.4f}' if isinstance(value, float) else f'{label}: {value}')
        score = metrics.get('score', metrics.get('match_score', metrics.get('mean_score', metrics.get('similarity'))))
        runner = metrics.get('runner', metrics.get('rival_score'))
        if score is not None and runner is not None:
            lines.append(f"Observed lead: {score - runner:.4f}")
        if not decision['references']:
            lines.append('No source observation IDs retained for this decision.')
        scores = metrics.get('recorded_scores') or ()
        if not any(k.rsplit('.',1)[-1] in ('runner','rival','rival_score','rival_cluster') for k in metrics) and len(scores)<2:
            lines.append('No competitor result retained.')
        for attempt in decision.get('previous_attempts', ()):
            label = attempt.get('reason') or 'Earlier comparison'
            details = [str(attempt[key]) for key in ('status', 'attachment_blocker') if attempt.get(key)]
            for key in ('score', 'threshold'):
                if attempt.get(key) is not None:
                    details.append(f"{key} {attempt[key]:.4f}")
            lines.append('Previous attempt · ' + ' · '.join([label, *details]))
        for edge in decision['merges']:
            route = edge.get('route') or 'recorded identity merge'
            lines.append(f"Merge: {edge['source'] or 'unknown'} → {edge['target'] or 'replay survivor'} ({route})")
        if decision['merge_source'] and not decision['merges']:
            lines.append(f"Recorded predecessor: {decision['merge_source']} (merge details unavailable)")
        lines.append(f"Matching policy: {decision['policy']}")
    return '\n'.join(lines)


def describe_diagnostics(result):
    if 'admission' not in result:
        return ''
    from .admission_panel import SOURCES, boundary, diagnostic_lines
    lines = ['', *diagnostic_lines(result['admission']),
             'Retained rejection: ' + (result.get('retained_rejection',result['rejection']) or 'none'),
             'Scan status: ' + result['scan_status'],
             'Individual quality gates do not establish identity membership.']
    if result.get('contract_current') is False:
        lines.append('Historical body collection contract differs from the current YAML.')
    for decision in result.get('recorded_decisions', []):
        lines.extend(('', 'Recorded ' + decision['status'] + ': ' + str(decision['recorded'].get('reason', 'unknown')),
                      'Policy: ' + decision['policy'] + (' (current)' if decision['current'] else ' (other policy)')))
        if decision.get('person'):
            lines.append('Recorded candidate identity: ' + decision['person'])
        lines.append(decision['explanation'])
    for group in result['admission']['groups']:
        lines.extend(('', group['stage'] + ' · ' + group['status'].upper(), SOURCES[group['configuration_source']]))
        for check in group['checks']:
            lines.append(f"[{check['status'].upper()}] {check.get('yaml_parameter', check['parameter'])}: {boundary(check)}")
            if check.get('note'):
                lines.append('    ' + check['note'])
        if group.get('note'):
            lines.append(group['note'])
    return '\n' + '\n'.join(lines)


class Inspector(Visual, Diagnostics):
    def __init__(self, root, reader, title, observation=None, *, previews=None):
        self.root, self.reader = root, reader
        self.previews, self.preview_scope = previews, None
        self.preview_images = {}
        self.detail_reader = reader
        self.worker = Worker('identity-inspector')
        factory = previews.fork if previews is not None else None
        self.image_worker = Worker('inspector-image', workers=2, resource=factory)
        self.reference_worker = Worker('inspector-reference', workers=2, resource=factory)
        self.image_cache = Cache(64*1048576, entries=48)
        self.current_row = None
        self.offset = 0
        self.refs, self.proofs = [], []
        self.filters = {}
        root.title('Identity inspector · ' + title)
        root.geometry('1080x720')
        panel = self.panel = ttk.Frame(root, padding=10)
        panel.pack(fill='both', expand=True)
        panel.rowconfigure(1, weight=1)
        panel.columnconfigure(1, weight=1)
        self.build_browser(panel, observation)
        right = ttk.Frame(panel)
        right.grid(row=1, column=1, sticky='nsew')
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=3)
        right.rowconfigure(2, weight=1)
        self.images = ImagePair(right)
        self.images.panels['A'].configure(text='Selected observation')
        self.images.panels['B'].configure(text='Recorded reference')
        self.images.compare(True)
        self.images.grid(row=0, column=0, sticky='nsew')
        refbar = ttk.Frame(right)
        refbar.grid(row=1, column=0, sticky='ew', pady=6)
        self.show_geometry = tk.BooleanVar(master=root, value=True)
        ttk.Checkbutton(refbar, text='Show geometry', variable=self.show_geometry,
                        command=self.toggle_geometry).pack(side='left', padx=(0,6))
        ttk.Label(refbar, text='Reference').pack(side='left')
        self.references = ttk.Combobox(refbar, state='readonly')
        self.references.pack(side='left', fill='x', expand=True, padx=4)
        self.references.bind('<<ComboboxSelected>>', self.show_reference)
        self.proof_button = ttk.Button(refbar, text='Recorded evidence', command=self.show_proofs)
        self.proof_button.pack(side='right')
        ttk.Button(refbar, text='Retry images', command=self.retry_images).pack(side='right')
        toolsbar=ttk.Frame(right)
        toolsbar.grid(row=3,column=0,sticky='ew')
        for name in ('A','B'):
            ttk.Button(toolsbar,text=f'Fit {name}',command=lambda n=name:self.images.fit(n)).pack(side='left')
            ttk.Button(toolsbar,text=f'{name} 100%',command=lambda n=name:self.images.set_zoom(n,1.)).pack(side='left')
        self.sync_zoom=tk.BooleanVar(master=root,value=False)
        ttk.Checkbutton(toolsbar,text='Sync viewports',variable=self.sync_zoom,command=self.sync_viewports).pack(side='left')
        self.notes = tk.Text(right, height=10, width=40, wrap='word', state='disabled')
        self.notes.grid(row=2, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(right, command=self.notes.yview)
        scrollbar.grid(row=2, column=1, sticky='ns')
        self.notes.configure(yscrollcommand=scrollbar.set)
        self.status = tk.StringVar()
        ttk.Label(panel, textvariable=self.status).grid(row=2, column=0, columnspan=2, sticky='w')
        self.build_visual(right)
        self.build_diagnostics(right)
        self.rows = {}
        self.copy_ids_button = CopyObservationIDs(self.listing.master, self.listing, self.selected_observation_ids,
                                                  self.status.set)
        self.copy_ids_button.grid(row=3, column=0, columnspan=2, sticky='w', pady=(3, 0))
        self.listing.bind('<<TreeviewSelect>>', self.copy_ids_button.sync_selection, add='+')
        self.poll_id = root.after(30, self.poll)
        self.search()

    def build_browser(self, panel, observation):
        bar = ttk.Frame(panel)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0,8))
        self.entries = {}
        for key, label, width in (('scene','Scene ID',9), ('cue','Cue',7), ('observation','Observation ID',32)):
            ttk.Label(bar, text=label).pack(side='left')
            entry = self.entries[key] = ttk.Entry(bar, width=width)
            entry.pack(side='left', padx=(3,9))
            entry.bind('<Return>', lambda _: self.search())
        if observation:
            self.entries['observation'].insert(0, observation)
        ttk.Button(bar, text='Search', command=self.search).pack(side='left')
        self.build_list(panel)

    def build_list(self, panel, *, extra_columns=()):
        left = ttk.Frame(panel)
        left.grid(row=1, column=0, sticky='nsew', padx=(0,8))
        columns = (('scene', 'Scene', 70), ('cue', 'Cue', 58), ('kind', 'Kind', 55), *extra_columns)
        self.listing = ttk.Treeview(left, show='headings', columns=[name for name, _, _ in columns], height=15)
        for name, label, width in columns:
            self.listing.heading(name, text=label)
            self.listing.column(name, width=width, stretch=False)
        self.listing.grid(row=0, column=0, sticky='nsew')
        left.rowconfigure(0, weight=1)
        scroll = ttk.Scrollbar(left, command=self.listing.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        self.listing.configure(yscrollcommand=scroll.set)
        self.listing.bind('<<TreeviewSelect>>', self.select)
        buttons = ttk.Frame(left)
        buttons.grid(row=1, column=0, columnspan=2)
        self.prev = ttk.Button(buttons, text='Previous', command=lambda: self.page(-1))
        self.next = ttk.Button(buttons, text='Next', command=lambda: self.page(1))
        self.prev.pack(side='left')
        self.next.pack(side='left')

    def selected_observation_ids(self):
        return list(dict.fromkeys(self.rows[item]['id'] for item in self.listing.selection() if item in self.rows))

    def text(self, value):
        self.notes.configure(state='normal')
        self.notes.delete('1.0', 'end')
        self.notes.insert('1.0', value)
        self.notes.configure(state='disabled')

    def clear_detail(self):
        if self.face_visibility_button is not None:
            self.face_visibility_button.state(['disabled'])
        self.detail_data=None
        self.decision_button.state(['disabled'])
        self.image_worker.invalidate()
        self.reference_worker.invalidate()
        self.current_row = None
        self.refs, self.proofs = [], []
        self.preview_scope = None
        self.preview_images.clear()
        self.images.show('A', None, '')
        self.preview_data.clear()
        if self.pin:
            self.display_preview('B', self.pin['preview'])
        else:
            self.images.show('B', None, '')
        self.references.set('')
        self.references.configure(values=())
        self.proof_button.state(['disabled'])
        self.text('')

    def reload_configuration(self):
        config = self.reader.config.reload()
        self.worker.invalidate()
        for window in list(self.visual_windows):
            window.close()
        self.image_cache.clear()
        self.unpin()
        if self.previews is not None and config != self.reader.config:
            self.image_worker.close()
            self.reference_worker.close()
            previous = self.previews
            self.previews = previous.fork(config=config)
            previous.close()
            self.image_worker = Worker('inspector-image', workers=2, resource=self.previews.fork)
            self.reference_worker = Worker('inspector-reference', workers=2, resource=self.previews.fork)
        return config

    def search(self):
        filters = {k: entry.get().strip() or None for k,entry in self.entries.items()}
        for key in ('scene','cue'):
            value = filters[key]
            if value is not None:
                if not value.isascii() or not value.isdecimal() or (key=='scene' and int(value)==0):
                    self.status.set('Enter a positive scene ID and a nonnegative cue index.')
                    return
                filters[key] = int(value) if key=='cue' else str(int(value))
        try:
            config = self.reload_configuration()
        except (OSError, ValueError) as error:
            self.error(error)
            return
        _, identity, performer, scope = self.reader.selector
        self.reader = self.detail_reader = IdentityReader(config, identity_id=identity, performer_id=performer, scope=scope)
        self.offset, self.filters = 0, filters
        self.page(0)

    def clear_page(self):
        self.rows.clear()
        self.listing.delete(*self.listing.get_children())
        self.clear_detail()
        self.prev.state(['disabled'])
        self.next.state(['disabled'])

    def page(self, direction):
        self.offset = max(0, self.offset + direction * PAGE_SIZE)
        self.clear_page()
        self.status.set('Loading observations…')
        self.worker.request(partial(self.reader.page, offset=self.offset, **self.filters),
                            self.show_page, self.error)

    def show_page(self, result):
        rows, more = result
        for row in rows:
            item = self.listing.insert('', 'end', values=self.row_values(row))
            self.rows[item] = row
        self.prev.state(['!disabled' if self.offset else 'disabled'])
        self.next.state(['!disabled' if more else 'disabled'])
        if rows:
            first = self.listing.get_children()[0]
            self.listing.selection_set(first)
            self.listing.focus(first)
        else:
            self.status.set('No observations match these filters.')

    def row_values(self, row):
        return row['scene'], row['cue'], row['kind']

    def select(self, _event=None):
        selection = self.listing.selection()
        row = self.rows.get(selection[0]) if selection else None
        if row is None:
            return
        self.clear_detail()
        self.current_row = dict(row, reader=self.detail_reader)
        self.status.set('Loading ' + row['id'])
        self.worker.request(partial(self.detail_reader.detail, row['kind'], row['id'], pixels=False),
                            partial(self.show_detail, row), self.error)

    def load_detail(self, reader, kind, address):
        result = reader.detail(kind, address)
        self.prepare_preview(kind, address, result['scope'], result, database=reader.config.database)
        return result

    def prepare_preview(self, kind, address, scope, result, *, database, full=False, cue=None, layers=None):
        previews = getattr(local, 'preview', None) or self.previews
        if previews is not None:
            result['image'] = previews.image(kind, address, scope, result['image'], geometry=result['geometry'], full=full, cue=cue)
        check_cancelled()
        result['mask_database'] = database
        self.annotate_preview(result, layers)

    def display_preview(self, panel, result):
        # Layer controls may change while a VTT crop is still loading.
        if result['layers'] != self.layers:
            self.repaint_preview(panel, result)
            return
        self.visual_preview(panel,result)
        if panel=='B' and self.pin:self.pin['preview']=result
        self.preview_images[panel] = result['image'], result['annotated']
        self.images.show(panel, *self.preview_images[panel][int(self.show_geometry.get())])

    def toggle_geometry(self):
        for panel, variants in self.preview_images.items():
            self.images.show(panel, *variants[int(self.show_geometry.get())])

    def sync_viewports(self):
        self.images.synchronized=self.sync_zoom.get()
        if self.images.synchronized:self.images.set_zoom('A',self.images.zooms['A'])
        self.images.layout()

    def show_detail(self, row, result):
        self.detail_data=result
        self.decision_button.state(['!disabled'])
        self.preview_scope = result['scope']
        if self.face_visibility_button is not None and row['kind'] == 'face':
            self.face_visibility_button.state(['!disabled'])
        self.request_selected()
        trace = result['trace']
        sharpness = gate_summary(result.get('admission') or {})
        if sharpness:
            sharpness += '\nView the measured crop in Decision details → Sharpness inputs.'
        evidence = describe_advice(result.get('suggestions')) + describe(trace) + describe_diagnostics(result)
        self.text('\n\n'.join(filter(None, (sharpness, evidence))))
        self.proofs.extend(result.get('recorded_decisions', []))
        for decision in trace['decisions']:
            self.refs.extend(decision['references'])
            self.proofs.extend(decision['merges'])
        self.refs.extend(result['associations'])
        labels = [f"{ref['label']} · {ref['kind']} · {ref['observation']}" for ref in self.refs]
        self.references.configure(values=labels)
        self.proof_button.state(['!disabled' if self.proofs else 'disabled'])
        self.status.set(f"Observation {row['id']} · {result['seconds']:g} s")
        if labels:
            self.references.current(0)
            self.show_reference()
        elif not self.pin:
            self.images.show('B', None, 'No recorded reference image')

    def show_reference(self, _event=None):
        if self.pin:return
        index = self.references.current()
        if index < 0:
            self.preview_images.pop('B',None);self.preview_data.pop('B',None)
            self.images.show('B',None,'No recorded reference image')
            return
        ref = self.refs[index]
        self.preview_images.pop('B', None)
        self.preview_data.pop('B', None)
        self.images.show('B', None, 'Loading reference…')
        self.reference_worker.request(partial(self.load_reference, self.detail_reader, ref['kind'], ref['observation'], self.preview_scope, layers=dict(self.layers)),
                            partial(self.display_preview, 'B'), partial(self.image_error,'B'))

    def load_reference(self, reader, kind, address, scope, *, full=False, cue=None, layers=None):
        key = (str(reader.config.database),stamp(reader.config.database),scope,kind,address,full,cue,tuple(sorted((layers or {}).items())))
        cache = getattr(self,'image_cache',None)
        result = cache.get(key) if cache else None
        if result is not None:
            return result
        result = reader.preview(kind, address)
        self.prepare_preview(kind, address, scope, result, database=reader.config.database, full=full, cue=cue, layers=layers)
        if cache and result['image'][0] is not None and stamp(reader.config.database)==key[1]:
            cache.put(key,result)
        return result

    def image_error(self, panel, error):
        self.images.show(panel,None,f'Preview failed ({type(error).__name__}). Use Retry images.')

    def retry_images(self):
        self.image_cache.clear()
        if self.current_row and self.preview_scope:
            self.request_selected(self.context_cue)
        self.show_reference()

    def show_proofs(self):
        window = tk.Toplevel(self.root)
        window.title('Recorded evidence')
        notes = tk.Text(window, wrap='word', width=85, height=30)
        notes.pack(side='left', fill='both', expand=True)
        scroll = ttk.Scrollbar(window, command=notes.yview)
        scroll.pack(side='right', fill='y')
        notes.configure(yscrollcommand=scroll.set)
        notes.insert('1.0', json.dumps(self.proofs, indent=2, ensure_ascii=False))
        notes.configure(state='disabled')

    def error(self, error):
        self.status.set(str(error))

    def poll(self):
        self.worker.poll()
        self.image_worker.poll()
        self.reference_worker.poll()
        self.poll_id = self.root.after(30, self.poll)

    def close(self):
        for window in list(self.visual_windows):window.close()
        self.root.after_cancel(self.poll_id)
        self.image_worker.close()
        self.reference_worker.close()
        self.worker.close(self.previews.close if self.previews is not None else lambda: None)
        self.panel.destroy()


def execute(args, config):
    title = ''
    if args.command == 'inspect-unassigned':
        from .unassigned_inspection import ScopeUnassignedReader
        from .unassigned_window import UnassignedInspector
        reader = ScopeUnassignedReader(config, scope=args.scope)
        inspector = UnassignedInspector
    elif args.command == 'inspect-scene':
        from .scene_inspection import SceneReader
        from .scene_window import SceneInspector
        reader = SceneReader(config, args.scene_id, scope=args.scope)
        inspector, title = SceneInspector, 'Scene ' + args.scene_id
    else:
        reader = IdentityReader(config, identity_id=args.identity_id, performer_id=args.performer_id, scope=args.scope)
        if args.command == 'inspect-performer':
            from .performer_window import PerformerInspector
            inspector = PerformerInspector
        else:
            inspector = Inspector
            title = 'Performer ' + args.performer_id if args.performer_id else 'Identity ' + args.identity_id
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError('The identity inspector requires a graphical desktop. Try python -m tkinter.') from error
    try:
        previews = None
        if not getattr(args, 'offline', True):
            from .inspection_crops import VttPreviews
            previews = VttPreviews(config)
        window = inspector(root, reader, title, getattr(args, 'observation_id', None), previews=previews)
        def quit_inspectors():
            for child in root.winfo_children():
                builder = getattr(child, 'solver_builder', None)
                if builder and not builder.discard():
                    return
            root.quit()
        root.protocol('WM_DELETE_WINDOW', quit_inspectors)
        try:
            root.mainloop()
        finally:
            root.withdraw()
            window.close()
            del window
    finally:
        root.destroy()
        gc.collect()
    return 0
