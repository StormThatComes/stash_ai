"""Native command builder shared by the standalone CLI and related inspector windows."""
from copy import deepcopy
from functools import partial
import os
import sqlite3
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, font, messagebox, simpledialog, ttk

from .builder_labels import labels
from .config import load
from .goal_builder_catalogue import Catalogue, context as catalogue_context
from .goal_builder_gallery import Gallery
from .goal_builder_plan import OPTIONS, Plan, command, command_parser
from .inspection_runtime import Worker


class GoalBuilder:
    def __init__(self, window, catalogue):
        self.window, self.catalogue = window, catalogue
        self.plan = Plan()
        self.review_ids = set()
        self.parser = command_parser()
        self.worker = Worker('solver-goal-validation')
        self.export_worker = Worker('solver-fragmentation-export')
        self.group_worker = Worker('solver-view-alternatives')
        self.saved = deepcopy(self.plan)
        self.shell = tk.StringVar(window, 'PowerShell' if os.name == 'nt' else 'Bash')
        self.message = tk.StringVar(window)
        window.title('Solver goal builder')
        window.geometry(f'{min(1280, window.winfo_screenwidth() - 32)}x780')
        bar = ttk.Frame(window, padding=4)
        bar.pack(fill='x')
        for label, action in [('Open draft…', self.open_draft), ('Save draft…', self.save),
                              ('Settings…', self.settings), ('VTT groups…', self.preview_groups)]:
            ttk.Button(bar, text=label, command=action).pack(side='left', padx=2)
        self.export_controls(window)
        ttk.Button(bar, text='Local groups…', command=self.local_groups).pack(side='left', padx=2)
        ttk.Button(bar, text='No body assignments…', command=partial(self.local_groups, True)).pack(side='left', padx=2)
        self.source = ttk.Label(bar)
        self.source.pack(side='left', padx=8)
        panes = ttk.Panedwindow(window, orient='horizontal')
        panes.pack(fill='both', expand=True)
        self.gallery = Gallery(panes, catalogue, self.message.set, self.toggle_cast_scene,
                               partial(self.edit, self.exclude_portrait_scene))
        panes.add(self.gallery, weight=3)
        right = ttk.Frame(panes, padding=5)
        panes.add(right, weight=2)
        for label, actions in [
            ('Performer goals', [('New merge group', self.merge), ('Move to group', self.move),
                                 ('Split performer', self.split)]),
            ('Selected observations', [('Add split examples', self.examples),
                                       ('Include in group', lambda: self.label('include')),
                                       ('Exclude from group', lambda: self.label('exclude'))])]:
            frame = ttk.LabelFrame(right, text=label, padding=3)
            frame.pack(fill='x', pady=2)
            for title, action in actions:
                ttk.Button(frame, text=title, command=partial(self.edit, action)).pack(side='left')
        cast = ttk.Frame(right)
        cast.pack(fill='x', pady=2)
        ttk.Button(cast, text='Complete cast scenes…', command=self.edit_cast_scenes).pack(side='left')
        self.cast_summary = ttk.Label(cast)
        self.cast_summary.pack(side='left', padx=4)
        ttk.Label(right, text='For split examples, select one sample per different person. Assigned examples must '
                             'resolve to different existing performers. Withheld samples are allowed.',
                  wraplength=410).pack(anchor='w', pady=5)
        tree_frame = ttk.Frame(right)
        tree_frame.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(tree_frame, show='tree', selectmode='browse')
        self.member_font = font.Font(root=window, font='TkDefaultFont')
        self.member_font.configure(weight='bold')
        self.tree.tag_configure('member', font=self.member_font)
        self.tree.tag_configure('review', foreground='#b91c1c', background='#fee2e2')
        scroll = ttk.Scrollbar(tree_frame, command=self.tree.yview)
        scroll.pack(side='right', fill='y')
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<Double-Button-1>', self.inspect_goal)
        self.gallery.bind('<<SolverPerformerSelection>>', self.highlight_selection)
        plan_actions = ttk.Frame(right)
        plan_actions.pack(fill='x')
        self.exclude_scene_button = ttk.Button(plan_actions, text='Exclude group from scene…',
                                               command=lambda: self.edit(self.exclude_group_scene))
        self.exclude_scene_button.pack(side='left')
        ttk.Button(plan_actions, text='Compare prior draft…',
                   command=partial(self.shared_cues, previous=True)).pack(side='left')
        ttk.Button(plan_actions,text='Shared cues & ownership…',command=self.shared_cues).pack(side='left')
        ttk.Button(plan_actions, text='Remove selected item', command=lambda: self.edit(self.remove)).pack(side='left')
        validation = ttk.Frame(right)
        validation.pack(fill='x')
        ttk.Button(validation,text='Review negative controls…',command=self.controls).pack(side='left')
        ttk.Button(validation,text='Replay group without each stage…',command=self.ablate).pack(side='left')
        bottom = ttk.Frame(window, padding=5)
        bottom.pack(fill='x')
        self.preview = tk.Text(bottom, height=3, width=70, wrap='word', state='disabled')
        self.preview.pack(fill='x')
        controls = ttk.Frame(bottom)
        controls.pack(fill='x')
        choice = ttk.Combobox(controls, textvariable=self.shell, values=('PowerShell','Bash'), width=12, state='readonly')
        choice.pack(side='left')
        choice.bind('<<ComboboxSelected>>', lambda _: self.refresh())
        self.copy_button = ttk.Button(controls, text='Copy command', command=lambda: self.check(copy=True))
        self.copy_button.pack(side='left', padx=4)
        ttk.Label(controls, textvariable=self.message, wraplength=800).pack(side='left', padx=3)
        self.refresh()
        self.timer = window.after(50, self.poll)
        window.protocol('WM_DELETE_WINDOW', self.close)
        window.bind('<Destroy>', self.destroyed, add='+')

    def poll(self):
        self.gallery.poll()
        self.worker.poll()
        self.export_worker.poll()
        self.group_worker.poll()
        self.timer = self.window.after(50, self.poll)

    def close(self):
        if not self.discard():
            return
        self.window.destroy()

    def destroyed(self, event):
        if event.widget is self.window:
            self.window.after_cancel(self.timer)
            self.gallery.close()
            self.worker.close()
            self.export_worker.close()
            self.group_worker.close()

    def discard(self):
        return self.plan == self.saved or messagebox.askyesno('Solver draft', 'Discard unsaved goal changes?',
                                                            parent=self.window)

    def edit(self, action):
        try:
            self.refresh(reveal=action())
        except ValueError as error:
            self.message.set(str(error))

    def portraits(self):
        if self.gallery.performer:
            return [self.gallery.performer]
        return list(self.gallery.selected_people)

    def add_merge(self, people):
        self.plan.add_members(people)
        return people[0]

    def merge(self):
        reveal = self.add_merge(self.portraits())
        self.gallery.selected_people.clear()
        self.gallery.load(self.gallery.offset)
        return reveal

    def edit_cast_scenes(self):
        value = simpledialog.askstring('Complete cast scenes',
            'Use the current cast as the limit for these scenes. Enter IDs or ranges (e.g. 32,51-55).',
            initialvalue=self.plan.complete_cast_scenes, parent=self.window)
        if value is not None:
            self.edit(partial(self.plan.set_cast_scenes, value))

    def toggle_cast_scene(self, scene, enabled):
        if scene is not None:
            self.edit(partial(self.plan.toggle_cast_scene, scene, enabled))

    def exclude_portrait_scene(self):
        people = self.portraits()
        if len(people) != 1:
            raise ValueError('Select or open one performer portrait to exclude from a scene.')
        return self.ask_excluded_scene(people[0])

    def exclude_group_scene(self):
        return self.ask_excluded_scene(self.group().members[0])

    def ask_excluded_scene(self, performer):
        if performer in self.plan.splits:
            raise ValueError('Scene exclusions require a performer outside the split goals.')
        group = self.plan.group_for(performer)
        target = 'merge group '+', '.join(group.members) if group else 'performer '+performer
        scene = simpledialog.askstring('Exclude from scene', f'Scene ID where {target} must be absent',
                                       initialvalue=self.gallery.group_scene or self.gallery.filters[1],
                                       parent=self.window)
        if scene is not None:
            self.plan.exclude_scene(performer, scene)
            return performer

    def selected_node(self):
        items = self.tree.selection()
        if not items:
            raise ValueError('Select a goal or member in the plan.')
        return self.nodes[items[0]]

    def group(self):
        group, _, _ = self.selected_node()
        if isinstance(group, str):
            raise ValueError('Select the destination merge group.')
        return group

    def controls(self):
        from .builder_holdout import queue, show
        self.gallery.zoom_worker.request(partial(queue,self.catalogue,deepcopy(self.plan.groups)),
                                         partial(show,self), self.gallery.failed)

    def ablate(self):
        from .group_interventions import run
        import json
        try:
            group = deepcopy(self.group())
        except ValueError as error:
            self.message.set(str(error))
            return
        path = filedialog.asksaveasfilename(parent=self.window,defaultextension='.json')
        if path:
            def saved(result):
                Path(path).write_text(json.dumps(result,indent=2),encoding='utf8')
                self.message.set('Saved four private rebuilds to '+path)
            self.gallery.zoom_worker.request(partial(run,self.catalogue,group),saved,self.gallery.failed)

    def shared_cues(self, *, previous=False):
        from .builder_collisions import show
        from .builder_review import review
        try:
            group = deepcopy(self.group())
        except ValueError as error:
            self.message.set(str(error))
            return
        path = None
        if previous:
            path = filedialog.askopenfilename(parent=self.window, filetypes=[('Prior solver draft', '*.json')])
            if not path:
                return
        self.gallery.zoom_worker.request(partial(review,self.catalogue,group,previous=path),
                                         partial(show,self), self.gallery.failed)

    def move(self):
        target = self.group()
        people = self.portraits()
        self.plan.add_members(people, target, move=True)
        self.gallery.selected_people.clear()
        self.gallery.load(self.gallery.offset)
        return people[0]

    def split(self):
        people = self.portraits()
        if len(people) != 1:
            raise ValueError('Select one performer to split.')
        self.plan.add_split(people[0], [])
        if self.gallery.performer != people[0]:
            self.gallery.browse(people[0])
        return people[0]

    def examples(self):
        if not self.gallery.performer or not self.gallery.selected_samples:
            raise ValueError('Open a performer portrait and select sample tiles first.')
        self.plan.add_split(self.gallery.performer, self.gallery.selected_samples)

    def label(self, kind):
        self.plan.label(self.group(), kind, list(self.gallery.selected_samples))

    def remove(self):
        goal, kind, value = self.selected_node()
        if isinstance(goal, str):
            if kind:
                self.plan.splits[goal].remove(value)
            else:
                del self.plan.splits[goal]
        elif kind == 'members' and len(goal.members) == 1 and goal.has_labels:
            raise ValueError('Select the group itself to remove its last member and labels.')
        elif not kind or kind == 'members' and len(goal.members) == 1:
            self.plan.groups.remove(goal)
        else:
            getattr(goal, kind).remove(value)

    def inspect_goal(self, _event):
        if not self.tree.selection():
            return
        goal, kind, value = self.selected_node()
        if isinstance(goal, str):
            self.gallery.browse(goal, scene='')
        elif kind == 'members':
            self.gallery.browse(value, scene='')
        elif kind in ('include', 'exclude'):
            self.gallery.inspect_observation(value)

    def highlight_selection(self, event=None):
        # Keep the destination group selected while marking the source portraits of a move.
        people = [self.gallery.performer] if self.gallery.performer else self.gallery.selected_people
        highlighted = self.member_rows.keys() & people
        for performer in self.highlighted ^ highlighted:
            row, caption = self.member_rows[performer]
            marker = '▶' if performer in highlighted else '✓'
            self.tree.item(row, text=f'{marker} {caption}')
        self.highlighted = highlighted
        if event and people:
            last = next(reversed(people))
            if last in highlighted:
                self.tree.see(self.member_rows[last][0])

    def refresh(self, *, reveal=None):
        self.worker.invalidate()
        if not self.export_button.instate(['disabled']):
            self.export_button.configure(text=self.export_caption())
        ranges = self.plan.cast_ranges
        count = sum(end - start + 1 for start, end in ranges)
        self.cast_summary.configure(text=f"{count} scene{'s' if count != 1 else ''}")
        self.gallery.set_cast_ranges(ranges)
        self.source.configure(text=f'Scope {self.catalogue.scope} · {self.catalogue.config.database.name}')
        old = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        self.nodes = {}
        memberships = {}
        self.member_rows = {}
        self.highlighted = set()
        if self.review_ids:
            self.review_ids.intersection_update(labels(self.plan))
        def node(parent, key, text, data, *, member=None, group=None):
            tags = ()
            if member is not None:
                memberships[member] = group
                self.member_rows[member] = key, text
                text = '✓ ' + text
                tags = ('member',)
            elif data[1] in ('include', 'exclude') and data[2] in self.review_ids:
                text = '! ' + text
                tags = ('review',)
            self.tree.insert(parent, 'end', iid=key, text=text, open=True, tags=tags)
            self.nodes[key] = data
        for index, group in enumerate(self.plan.groups):
            key = f'g{index}'
            node('', key, f'Merge {index+1} · '+', '.join(group.members), (group, None, None))
            for kind, prefix in [('members','Performer'), ('include','Include'), ('exclude','Exclude'),
                                 ('excluded_scenes', 'Excluded from scene')]:
                for item in getattr(group, kind):
                    node(key, f'{key}-{kind}-{item}', f'{prefix} {item}', (group, kind, item),
                         member=item if kind == 'members' else None, group=f'Merge {index+1}')
        in_sets = set(memberships)
        for performer, examples in self.plan.splits.items():
            key = 's'+performer
            node('', key, 'Split performer '+performer, (performer, None, None), member=performer, group='Split')
            for oid in examples:
                node(key, f'{key}-{oid}', 'Different person · '+oid, (performer, 'examples', oid))
        self.gallery.set_memberships(memberships, in_sets)
        self.highlight_selection()
        selected = self.member_rows[reveal][0] if reveal in self.member_rows else next(iter(old), None)
        if selected and self.tree.exists(selected):
            self.tree.selection_set(selected)
            if reveal is not None:
                self.tree.see(selected)
        self.message.set('')
        args = self.plan.arguments(self.catalogue.context)
        try:
            parsed = self.parser.parse_args(args)
            if parsed.max_trials < 1:
                raise ValueError('Total trial budget must be positive.')
            self.check()
        except ValueError as error:
            self.copy_button.state(['disabled'])
            self.message.set(str(error) if self.nodes else 'Add a merge or split goal to build a command.')
        self.command_text = command(args, self.shell.get()) if self.nodes or self.plan.complete_cast_scenes else ''
        self.preview.configure(state='normal')
        self.preview.delete('1.0', 'end')
        self.preview.insert('1.0', self.command_text)
        self.preview.configure(state='disabled')

    def check(self, copy=False):
        self.copy_button.state(['disabled'])
        self.message.set('Checking goals against the retained database…')
        def done(_):
            self.copy_button.state(['!disabled'])
            self.message.set('Goal selectors checked.')
            if copy:
                self.window.clipboard_clear()
                self.window.clipboard_append(self.command_text)
                self.message.set('Copied '+self.shell.get()+' command.')
        self.worker.request(partial(self.catalogue.validate, deepcopy(self.plan), full=copy), done,
                            lambda error: self.message.set(str(error)))

    def export_controls(self,window):
        from .extended_review import MODES
        row=ttk.Frame(window,padding=(6,0,6,4))
        row.pack(fill='x')
        ttk.Label(row,text='Export mode').pack(side='left')
        self.export_mode=tk.StringVar(window,'Standard')
        self.mode_choice=ttk.Combobox(row,textvariable=self.export_mode,state='readonly',
                                      values=tuple(m.title() for m in MODES),width=10)
        self.mode_choice.pack(side='left',padx=5)
        self.export_vtt=tk.BooleanVar(window,True)
        ttk.Checkbutton(row,text='VTT diagrams',variable=self.export_vtt).pack(side='left',padx=2)
        self.export_button=ttk.Button(row,text=self.export_caption(),command=self.export_review)
        self.export_button.pack(side='left',padx=5)
        self.previous_zip=self.last_zip=None
        self.compare_last=tk.BooleanVar(window,True)
        self.compare_toggle=ttk.Checkbutton(row,text='Compare last',variable=self.compare_last,
                                            command=self.export_hint)
        self.compare_toggle.pack(side='left',padx=3)
        ttk.Button(row,text='Choose ZIP…',command=self.choose_previous).pack(side='left')
        self.clear_previous=ttk.Button(row,text='Clear',command=self.reset_previous)
        self.clear_previous.pack(side='left',padx=2)
        self.mode_hint=ttk.Label(row,wraplength=390)
        self.mode_hint.pack(side='left',padx=5)
        self.export_mode.trace_add('write',lambda *_: self.export_hint())
        self.export_hint()

    def baseline(self):
        if self.previous_zip:
            return self.previous_zip
        if self.export_mode.get()!='Standard' and self.compare_last.get():
            return self.last_zip

    def choose_previous(self):
        path=filedialog.askopenfilename(parent=self.window,title='Compare against this Builder report',
                                        filetypes=[('Fragmentation report','*.zip')])
        if path:
            self.previous_zip=path
            self.export_hint()

    def reset_previous(self):
        self.previous_zip=None
        self.compare_last.set(False)
        self.export_hint()

    def export_hint(self):
        mode=self.export_mode.get()
        self.compare_toggle.state(['disabled' if self.previous_zip or mode=='Standard' else '!disabled'])
        previous=self.baseline()
        self.clear_previous.state(['!disabled' if previous else 'disabled'])
        hint={'Standard':'Compact report','Extended':'All pairs and retained diagnostics',
              'Replay':'Private · includes biometric vectors'}[mode]
        self.mode_hint.configure(text=hint+(' · vs '+Path(previous).name if previous else ''))

    def export_caption(self):
        return 'Export fragmentation…' if self.plan.groups or self.plan.splits else 'Export latest run…'

    def preview_groups(self):
        from .view_group_preview import preview, show
        selected = frozenset(map(str, self.portraits()))
        if not selected:
            self.message.set('Select a performer portrait to review competing groups.')
            return
        self.message.set('Checking complete view groups and all competing identities…')
        def ready(rows):
            self.message.set(f'Found {len(rows)} VTT alternatives for review.')
            show(self, rows)
        self.group_worker.request(partial(preview, self.catalogue, selected), ready,
                                  lambda error: self.message.set(str(error)))

    def local_groups(self, zero=False):
        from .local_group_review import review_rows, zero_scenes, show
        self.message.set('Reading current scene memberships…')
        def ready(rows):
            self.message.set(f'{len(rows)} rows available for review.')
            show(self, rows, zero)
        self.group_worker.request(partial(zero_scenes if zero else review_rows, self.catalogue),
                                  ready, lambda error: self.message.set(str(error)))

    def export_review(self):
        from .fragmentation_review import export
        plan = deepcopy(self.plan) if self.plan.groups or self.plan.splits else None
        vtt = self.export_vtt.get()
        mode = self.export_mode.get().lower()
        previous = self.baseline()
        if mode=='replay' and not messagebox.askyesno('Private Replay export',
                'This ZIP contains reusable biometric vectors. Keep it private. '
                'Use Extended when sharing diagnostics without raw vectors. Continue?',
                parent=self.window,default='no'):
            return
        title = 'New report with VTT diagrams (no source images)' if vtt else 'New report without VTT diagrams'
        filename = {'standard':'fragmentation.zip','extended':'fragmentation-extended.zip',
                    'replay':'fragmentation-private-replay.zip'}[mode]
        path = filedialog.asksaveasfilename(parent=self.window, title=title,
            defaultextension='.zip', filetypes=[('Fragmentation report', '*.zip')],
            initialfile=filename, confirmoverwrite=False)
        if not path:
            return
        self.export_button.state(['disabled'])
        self.export_button.configure(text='Exporting…')
        self.message.set('Exporting the current plan and retained decisions…' if plan else
                         'Exporting the latest recognition rebuild without labels…')

        def finish(message):
            self.export_button.configure(text=self.export_caption())
            self.export_button.state(['!disabled'])
            self.message.set(message)

        def done(summary):
            self.last_zip=path
            self.export_hint()
            hint = ' · Open vtt.html after extraction' if vtt else ''
            if 'comparison' in summary:
                hint += ' · See comparison.json' if summary['comparison']['same_complete_scenes'] else ' · Different scene coverage'
            if mode!='standard' and not summary['inference']['counts'].get('cues'):
                hint += ' · No inference history. Use --review-trace on a fresh scan.'
            finish(f"Exported {Path(path).name} · {summary['groups']} groups · {summary['scenes']} scenes{hint}")

        def checked_export():
            if plan is not None:
                self.catalogue.validate(plan, full=True)
            return export(self.catalogue.config, self.catalogue.context, plan, path, vtt=vtt, mode=mode, previous=previous)

        self.export_worker.request(checked_export, done,
                                   lambda error: finish(f'Export failed · {error}'))

    def save(self):
        path = filedialog.asksaveasfilename(parent=self.window, defaultextension='.json',
                                           filetypes=[('Solver draft', '*.json')])
        if path:
            try:
                from .builder_labels import freeze
                self.plan.save(path, self.catalogue.context, fingerprints=freeze(self.plan,self.catalogue))
                self.saved = deepcopy(self.plan)
                self.message.set('Saved draft · '+Path(path).name)
            except (OSError, ValueError, sqlite3.Error) as error:
                self.message.set(str(error))

    def open_draft(self):
        path = filedialog.askopenfilename(parent=self.window, filetypes=[('Solver draft', '*.json')])
        if path:
            try:
                from .builder_labels import restore
                moved, review = 0, []
                def rebind(plan, frozen):
                    nonlocal moved, review
                    moved, review = restore(plan,self.catalogue,frozen)
                plan = Plan.read(path, self.catalogue.context, rebind=rebind)
                if self.discard():
                    self.plan = plan
                    self.review_ids = set(review)
                    self.saved = deepcopy(plan)
                    self.gallery.selected_people.clear()
                    self.gallery.browse(None)
                    self.refresh()
                    if moved:
                        self.saved = None
                        self.message.set(f'Rematched {moved} draft labels. Save to persist the new IDs.')
                    if review:
                        messagebox.showwarning('Review draft labels',
                            f'{len(review)} labels could not be verified. Original IDs kept for review.\n'
                            + '\n'.join(review[:20]),parent=self.window)
            except (ValueError, OSError, sqlite3.Error) as error:
                self.message.set(str(error))

    def settings(self):
        window = tk.Toplevel(self.window)
        window.title('Solver settings')
        window.transient(self.window)
        window.grab_set()
        fields = {}
        context = self.catalogue.context
        for row, (key, label) in enumerate([('yaml','Input YAML'), ('database','Faces database'), ('scope','Stash scope'),
                                           *OPTIONS.items()]):
            ttk.Label(window, text=label).grid(row=row, column=0, sticky='w', padx=5)
            var = fields[key] = tk.StringVar(window, context.get(key, self.plan.options.get(key, '')))
            if key == 'goal-policy':
                entry = ttk.Combobox(window, values=('', 'identity', 'identity-physical', 'strict'),
                                     textvariable=var, state='readonly')
            elif key == 'yaml-mode':
                entry = ttk.Combobox(window, values=('', 'full', 'diff'), textvariable=var, state='readonly')
            else:
                entry = ttk.Entry(window, textvariable=var, width=47)
            entry.grid(row=row, column=1, sticky='ew', pady=2)
            if key in ('yaml', 'database', 'solver-validation', 'checkpoint', 'output', 'yaml-output'):
                def choose(k=key, v=var):
                    picker = filedialog.askopenfilename if k in ('yaml','database','solver-validation') else filedialog.asksaveasfilename
                    if path := picker(parent=window):
                        v.set(path)
                ttk.Button(window, text='Browse…', command=choose).grid(row=row, column=2)
        row = len(fields)
        first = tk.BooleanVar(window, self.plan.goal_first)
        resume = tk.BooleanVar(window, self.plan.resume)
        for title, variable in [('Screen goals first',first), ('Resume checkpoint',resume)]:
            ttk.Checkbutton(window, text=title, variable=variable).grid(row=row, column=1, sticky='w')
            row += 1
        error = ttk.Label(window, wraplength=430)
        error.grid(row=row, columnspan=3)
        def apply():
            values = {key: v.get().strip() for key,v in fields.items()}
            try:
                catalogue = self.catalogue
                if any(values[key] != context[key] for key in ('yaml', 'database', 'scope')):
                    config = load(values['yaml'] or None, database=values['database'] or None, solver_profile=True)
                    catalogue = Catalogue(config, values['scope'])
                    # Keep existing goals bound to the same database, scope and recognition namespace.
                    if (self.nodes or self.plan.complete_cast_scenes) and (catalogue.scope, config.database, catalogue.ns) != (
                            self.catalogue.scope, self.catalogue.config.database, self.catalogue.ns):
                        raise ValueError('Remove existing goals before switching catalogue or scope.')
                plan = deepcopy(self.plan)
                plan.options = {key: values[key] for key in OPTIONS if values[key]}
                plan.goal_first, plan.resume = first.get(), resume.get()
                # Validate settings even for a draft with no goals or a split still being assembled.
                probe = Plan(groups=[], options=plan.options, goal_first=plan.goal_first, resume=plan.resume)
                probe.add_members(['1'])
                self.parser.parse_args(probe.arguments(catalogue.context))
                if catalogue is not self.catalogue:
                    self.catalogue = self.gallery.catalogue = catalogue
                    self.gallery.selected_people.clear()
                    self.gallery.browse(None)
                self.plan = plan
                self.refresh()
                window.destroy()
            except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                error.configure(text=str(exc))
        ttk.Button(window, text='Apply', command=apply).grid(row=row+1, column=1, sticky='e', pady=5)


def open_for(parent, config, scope, *, performers=(), observations=(), scene=None, pair=False):
    """Related Tk inspectors share one editor per catalogue, including child/graph windows."""
    root = parent._root()
    key = catalogue_context(config, scope)
    editor = next((widget.solver_builder for widget in root.winfo_children()
                   if hasattr(widget, 'solver_builder') and widget.solver_builder.catalogue.context == key), None)
    if editor is None:
        if config.source_path:
            config = load(config.source_path, database=config.database, solver_profile=True)
        catalogue = Catalogue(config, scope)
        window = tk.Toplevel(root)
        editor = window.solver_builder = GoalBuilder(window, catalogue)
    editor.window.deiconify()
    editor.window.lift()
    if pair:
        editor.edit(partial(editor.add_merge, performers))
    elif performers or observations or scene:
        gallery = editor.gallery
        gallery.selected_people = dict.fromkeys(performers)
        gallery.browse(performers[0] if len(performers) == 1 else None, observations, scene=scene or '')
    return editor


def execute(args, config):
    catalogue = Catalogue(config, args.scope)
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError('Solver builder requires a graphical desktop. Check with python -m tkinter.') from error
    GoalBuilder(root, catalogue)
    root.mainloop()
    return 0
