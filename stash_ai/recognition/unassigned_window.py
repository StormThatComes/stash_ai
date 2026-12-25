"""All-scene unassigned observations with the scene inspector's evidence panel."""
from tkinter import ttk

from .identity_window import Inspector
from .body_diagnostics import FILTERS
from .unassigned_inspection import ScopeUnassignedReader


class UnassignedInspector(Inspector):
    def build_browser(self, panel, observation):
        self.active_scope = self.reader.scope
        self.root.title('Unassigned observations · All scenes')
        self.root.geometry('1440x850')
        toolbar = ttk.Frame(panel)
        toolbar.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 8))
        bar = ttk.Frame(toolbar)
        bar.pack(fill='x')
        ttk.Label(bar, text='Kind / state / reason').pack(side='left')
        self.group = ttk.Combobox(bar, width=64, state='disabled')
        self.group.pack(side='left', padx=6)
        self.group.bind('<<ComboboxSelected>>', self.select_group)
        ttk.Button(bar, text='Refresh', command=self.search).pack(side='left')
        self.scene_button = ttk.Button(bar, text='Inspect scene', command=self.open_scene)
        self.scene_button.pack(side='left', padx=4)
        self.scope_label = ttk.Label(bar)
        self.scope_label.pack(side='left', padx=6)

        filters = ttk.Frame(toolbar)
        filters.pack(side='bottom', fill='x')
        for field, title in [('scene_id', 'Scene'), ('minimum', 'Min sharpness'), ('metric', 'Kim above cap'),
                             ('max_gap', 'Max excess')]:
            ttk.Label(filters, text=title).pack(side='left')
            widget = (ttk.Combobox(filters, values=('', 'motion', 'defocus', 'blur', 'missing'),
                                  state='readonly', width=9) if field == 'metric' else ttk.Entry(filters, width=8))
            setattr(self, field, widget)
            widget.pack(side='left', padx=3)
            widget.bind('<Return>', lambda _: self.search())
        ttk.Label(filters, text='Body evidence').pack(side='left')
        self.evidence = ttk.Combobox(filters, values=('', *FILTERS), state='readonly', width=34)
        self.evidence.pack(side='left', padx=3)
        self.evidence.bind('<<ComboboxSelected>>', lambda _: self.search())
        self.build_list(panel, extra_columns=(('state', 'State', 205), ('reason', 'Decision reason', 200),
                                              ('gap', 'Kim excess', 85), ('id', 'Observation ID', 255)))

    def search(self):
        try:
            config = self.reload_configuration()
            def optional(widget):
                return float(widget.get()) if widget.get().strip() else None
            self.reader = ScopeUnassignedReader(config, scope=self.reader.scope, scene=self.scene_id.get().strip(),
                minimum=optional(self.minimum), metric=self.metric.get(), max_gap=optional(self.max_gap),
                evidence=self.evidence.get())
        except (ValueError, OSError) as error:
            self.error(error)
            return
        self.clear_page()
        self.group.configure(state='disabled', values=())
        self.group.set('')
        self.scope_label.configure(text='')
        self.status.set('Loading unassigned observations across all scenes…')
        self.worker.request(self.reader.groups, self.show_groups, self.error)

    def show_groups(self, result):
        self.active_scope, groups = result
        self.scope_label.configure(text=f'Scope {self.active_scope}' if self.active_scope else '')
        total = sum(g['count'] for g in groups)
        labels = [f'All unassigned ({total})']
        self.group_filters = [{}]
        withheld = sum(g['count'] for g in groups if g['state'] == 'withheld')
        if withheld:
            labels.append(f'All withheld ({withheld})')
            self.group_filters.append(dict(state='withheld'))
        for kind in ('face', 'body'):
            states = [g for g in groups if g['kind'] == kind]
            if states:
                labels.append(f"{kind.capitalize()} · all states ({sum(g['count'] for g in states)})")
                self.group_filters.append(dict(kind=kind))
            for group in states:
                label = f"{kind.capitalize()} · {group['state']}"
                filters = dict(kind=kind, state=group['state'])
                labels.append(f"{label} ({group['count']})")
                self.group_filters.append(filters)
                for reason in group.get('reasons', ()):
                    labels.append(f"{label} · {reason['reason']} ({reason['count']})")
                    self.group_filters.append(dict(filters, reason=reason['reason']))
        self.group.configure(values=labels, state='readonly' if groups else 'disabled')
        previous = self.filters if self.filters in self.group_filters else {}
        self.group.current(self.group_filters.index(previous))
        if groups:
            self.select_group()
        else:
            self.status.set('No unassigned observations in the current scans for this scope and YAML.')

    def select_group(self, _event=None):
        self.filters = self.group_filters[self.group.current()]
        self.offset = 0
        self.page(0)

    def row_values(self, row):
        reason = row['reason']
        if reason == 'unknown_reason' and row['state'] not in ('withheld', 'provisional'):
            reason = ''
        from .scene_inspection import support_text
        reason += support_text(row)
        return row['scene'], row['cue'], row['kind'], row['state'], reason, (f"{row['gap']:.4f}" if 'gap' in row else ''), row['id']

    def clear_detail(self):
        super().clear_detail()
        self.scene_button.state(['disabled'])

    def select(self, event=None):
        selected = self.listing.selection()
        if selected and selected[0] in self.rows:
            self.detail_reader = self.reader.owner(self.rows[selected[0]])
            super().select(event)
            self.scene_button.state(['!disabled'])
        elif self.current_row is not None:
            self.worker.invalidate()
            self.clear_detail()

    def open_scene(self, row=None):
        from .performer_window import open_window
        from .scene_inspection import SceneReader
        from .scene_window import SceneInspector

        row = row or self.current_row
        if row:
            reader = SceneReader(self.reader.config, row['scene'], scope=row.get('scope', self.active_scope))
            scene = open_window(self, SceneInspector, reader)
            scene.open_row(row)
            return scene

    def open_row(self, row):
        # References and other people in the cue can have any state. Inspect
        # those in their source scene if they aren't on the current page.
        for item, entry in self.rows.items():
            if (entry['kind'], entry['id'], entry['state']) == (row['kind'], row['id'], row['state']):
                self.listing.selection_set(item)
                self.listing.see(item)
                return
        return self.open_scene(row)
