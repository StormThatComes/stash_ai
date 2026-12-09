"""All-scene withheld observations with the scene inspector's evidence panel."""
from tkinter import ttk

from .identity_window import Inspector
from .withheld_inspection import WithheldReader


class WithheldInspector(Inspector):
    def build_browser(self, panel, observation):
        self.active_scope = self.reader.scope
        self.root.title('Withheld observations · All scenes')
        self.root.geometry('1440x850')
        bar = ttk.Frame(panel)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 8))
        ttk.Label(bar, text='Kind / reason').pack(side='left')
        self.group = ttk.Combobox(bar, width=52, state='disabled')
        self.group.pack(side='left', padx=6)
        self.group.bind('<<ComboboxSelected>>', self.select_group)
        ttk.Button(bar, text='Refresh', command=self.search).pack(side='left')
        self.scene_button = ttk.Button(bar, text='Inspect scene', command=self.open_scene)
        self.scene_button.pack(side='left', padx=4)
        self.scope_label = ttk.Label(bar)
        self.scope_label.pack(side='left', padx=6)

        self.build_list(panel, extra_columns=(('reason', 'Withheld reason', 235), ('id', 'Observation ID', 255)))

    def search(self):
        try:
            config = self.reload_configuration()
        except (ValueError, OSError) as error:
            self.error(error)
            return
        self.reader = WithheldReader(config, scope=self.reader.scope)
        self.clear_page()
        self.group.configure(state='disabled', values=())
        self.group.set('')
        self.scope_label.configure(text='')
        self.status.set('Loading withheld observations across all scenes…')
        self.worker.request(self.reader.groups, self.show_groups, self.error)

    def show_groups(self, result):
        self.active_scope, groups = result
        self.scope_label.configure(text=f'Scope {self.active_scope}' if self.active_scope else '')
        total = sum(g['count'] for g in groups)
        labels = [f'All withheld ({total})']
        self.group_filters = [{}]
        for kind in ('face', 'body'):
            reasons = [g for g in groups if g['kind'] == kind]
            if reasons:
                labels.append(f"{kind.capitalize()} · all reasons ({sum(g['count'] for g in reasons)})")
                self.group_filters.append(dict(kind=kind))
            for group in reasons:
                labels.append(f"{kind.capitalize()} · {group['reason']} ({group['count']})")
                self.group_filters.append(dict(kind=kind, reason=group['reason']))
        self.group.configure(values=labels, state='readonly' if groups else 'disabled')
        previous = self.filters if self.filters in self.group_filters else {}
        self.group.current(self.group_filters.index(previous))
        if groups:
            self.select_group()
        else:
            self.status.set('No withheld observations in the current scans for this scope and YAML.')

    def select_group(self, _event=None):
        self.filters = self.group_filters[self.group.current()]
        self.offset = 0
        self.page(0)

    def row_values(self, row):
        return row['scene'], row['cue'], row['kind'], row['reason'], row['id']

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
        # those in their source scene without inserting them in the withheld list.
        for item, entry in self.rows.items():
            if row['state'] == 'withheld' and (entry['kind'], entry['id']) == (row['kind'], row['id']):
                self.listing.selection_set(item)
                self.listing.see(item)
                return
        return self.open_scene(row)
