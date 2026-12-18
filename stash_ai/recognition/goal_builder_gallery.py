"""Paged portrait and sample picker. Tk holds images only for the visible page."""
from bisect import bisect_left
from functools import partial
from operator import itemgetter
import tkinter as tk
from tkinter import ttk
from PIL import ImageTk

from .goal_builder_catalogue import PAGE
from .inspection_runtime import Worker


class Gallery(ttk.Frame):
    def __init__(self, parent, catalogue, status, set_cast_scene, exclude_performer_scene):
        super().__init__(parent, padding=4)
        self.catalogue, self.status = catalogue, status
        self.set_cast_scene = set_cast_scene
        self.scene_worker = Worker('solver-scene-groups')
        self.group_scene = None
        self.scene_ids = []
        self.scene_performers = {}
        self.in_sets = set()
        self.cast_ranges = []
        self.worker = Worker('solver-portraits')
        self.zoom_worker = Worker('solver-sample-preview')
        self.performer = None
        self.selected_people, self.selected_samples = {}, {}
        self.memberships = {}
        self.portrait_tiles = {}
        self.filters = ('', '')
        self.offset = 0
        self.photos = []
        bar = ttk.Frame(self)
        bar.pack(fill='x')
        self.back = ttk.Button(bar, text='← Portraits', command=lambda: self.browse(None))
        self.back.pack(side='left')
        self.search, self.scene = tk.StringVar(self), tk.StringVar(self)
        for label, variable in [('Performer ID', self.search), ('Scene', self.scene)]:
            ttk.Label(bar, text=label).pack(side='left')
            entry = ttk.Entry(bar, width=8, textvariable=variable)
            entry.pack(side='left')
            entry.bind('<Return>', self.apply_filters)
        ttk.Button(bar, text='Filter', command=self.apply_filters).pack(side='left')
        self.grouped = tk.BooleanVar(self, False)
        ttk.Checkbutton(bar, text='Group by scene', variable=self.grouped, command=self.reload_groups).pack(side='left')
        heading = ttk.Frame(self)
        heading.pack(fill='x', pady=4)
        self.show_masks = tk.BooleanVar(self, False)
        self.mask_button = ttk.Checkbutton(heading, text='Show body masks', variable=self.show_masks,
                                           command=lambda: self.load(self.offset))
        self.title = ttk.Label(heading)
        self.title.pack(side='left')
        body = ttk.Frame(self)
        body.pack(fill='both', expand=True)
        self.groups_box = ttk.LabelFrame(body, text='Scenes · in sets')
        self.scene_labels = tk.Variable(self, value=())
        self.groups_list = tk.Listbox(self.groups_box, width=16, exportselection=False, listvariable=self.scene_labels)
        self.groups_list.grid(row=0, column=0, sticky='nsew')
        self.groups_box.rowconfigure(0, weight=1)
        scroll = ttk.Scrollbar(self.groups_box, command=self.groups_list.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        self.groups_list.configure(yscrollcommand=scroll.set)
        self.groups_list.bind('<<ListboxSelect>>', self.select_group)
        self.cast_checked = tk.BooleanVar(self, False)
        self.cast_button = ttk.Checkbutton(self.groups_box, text='Complete cast', variable=self.cast_checked,
                                          command=lambda: self.set_cast_scene(self.group_scene, self.cast_checked.get()))
        self.cast_button.grid(row=1, column=0, columnspan=2)
        self.tiles = ttk.Frame(body)
        self.tiles.pack(side='left', fill='both', expand=True)
        ttk.Style(self).map('SolverSample.Toolbutton', background=[('selected', '#cce6ff')],
                            foreground=[('selected', '#0a416f')])
        for col in range(3):
            self.tiles.columnconfigure(col, weight=1, uniform='gallery')
        for row in range(4):
            self.tiles.rowconfigure(row, weight=1, uniform='gallery')
        nav = ttk.Frame(self)
        nav.pack(fill='x', pady=4)
        self.prev = ttk.Button(nav, text='Previous', command=lambda: self.load(self.offset-PAGE))
        self.next = ttk.Button(nav, text='Next', command=lambda: self.load(self.offset+PAGE))
        self.prev.pack(side='left')
        self.next.pack(side='left')
        self.range = ttk.Label(nav)
        self.range.pack(side='left')
        ttk.Button(nav, text='Clear selection', command=self.clear).pack(side='right')
        self.exclude_scene_button = ttk.Button(nav, text='Exclude performer from scene…', command=exclude_performer_scene)
        self.exclude_scene_button.pack(side='right')
        self.browse(None)

    @property
    def selected(self):
        return self.selected_samples if self.performer else self.selected_people

    def clear(self):
        self.selected.clear()
        self.selected_samples.clear()
        self.event_generate('<<SolverPerformerSelection>>')
        self.load(self.offset)

    def apply_filters(self, _event=None):
        search, scene = self.search.get().strip(), self.scene.get().strip()
        if any(value and (not value.isascii() or not value.isdecimal()) for value in (scene, search)):
            self.status('Use numeric IDs.')
            return
        self.filters = search, scene
        self.reload_groups()

    def inspect_observation(self, observation):
        def reveal(location):
            performer, scene, sample, offset = location
            self.browse(performer, [sample], scene='', preferred_scene=scene, offset=offset)

        def unavailable(error):
            self.status(str(error))
            if self.grouped.get() and not self.scene_ids:
                self.reload_groups()

        # Supersede any scene list still loading, including the one started by Open draft.
        self.scene_worker.request(partial(self.catalogue.locate_sample, observation, grouped=self.grouped.get()),
                                  reveal, unavailable)

    def browse(self, performer, observations=(), *, scene=None, preferred_scene=None, offset=0):
        if scene is not None:
            self.search.set('')
            self.scene.set(scene)
            self.filters = '', scene
        self.performer = performer
        self.selected_samples = dict.fromkeys(observations)
        self.back.state(['!disabled' if performer else 'disabled'])
        if performer:
            self.mask_button.pack(side='right', before=self.title)
        else:
            self.mask_button.pack_forget()
        self.event_generate('<<SolverPerformerSelection>>')
        self.reload_groups(preferred_scene=preferred_scene, offset=offset)

    def reload_groups(self, *, preferred_scene=None, offset=0):
        previous = preferred_scene or self.group_scene
        self.scene_worker.invalidate()
        self.group_scene = None
        self.scene_ids = []
        self.scene_performers = {}
        self.scene_labels.set(())
        self.sync_cast()
        if self.grouped.get():
            self.groups_box.pack(side='left', fill='y', before=self.tiles)
            self.load(0)
            self.range.configure(text='Loading scenes…')
            search, scene = self.filters
            self.scene_worker.request(partial(self.catalogue.scene_performers, search, scene, self.performer),
                                      partial(self.show_groups, previous, offset), self.failed)
        else:
            self.groups_box.pack_forget()
            self.load(offset)

    def show_groups(self, previous, offset, scenes):
        if not scenes:
            self.range.configure(text='No matching scenes')
            return
        self.scene_performers = scenes
        self.scene_ids = list(scenes)
        self.update_scene_labels()
        index = self.scene_ids.index(previous) if previous in scenes else 0
        self.groups_list.selection_set(index)
        self.groups_list.see(index)
        self.select_group(offset=offset if previous in scenes else 0)

    def select_group(self, _event=None, *, offset=0):
        selection = self.groups_list.curselection()
        if selection:
            scene = self.scene_ids[selection[0]]
            if scene != self.group_scene:
                self.scene_worker.invalidate()
                self.group_scene = scene
                self.sync_cast()
                self.load(offset)

    def set_cast_ranges(self, ranges):
        if ranges != self.cast_ranges:
            self.cast_ranges = ranges
            self.update_scene_labels()
            self.sync_cast()

    def cast_complete(self, scene):
        scene_id = int(scene)
        # The plan stores sorted, disjoint inclusive ranges.
        index = bisect_left(self.cast_ranges, scene_id, key=itemgetter(1))
        return index < len(self.cast_ranges) and self.cast_ranges[index][0] <= scene_id

    def update_scene_labels(self):
        labels = []
        for scene, performers in self.scene_performers.items():
            marker = '✓ ' if self.cast_complete(scene) else ''
            assigned = sum(pid in self.in_sets for pid in performers)
            labels.append(f'{marker}{scene} · {assigned}/{len(performers)}')
        self.scene_labels.set(tuple(labels))

    def sync_cast(self):
        self.cast_checked.set(self.group_scene is not None and self.cast_complete(self.group_scene))
        self.cast_button.state(['disabled' if self.group_scene is None else '!disabled'])

    def load(self, offset):
        self.zoom_worker.invalidate()
        self.offset = max(0, offset)
        self.next.state(['disabled'])
        self.prev.state(['disabled'])
        for widget in self.tiles.winfo_children():
            widget.destroy()
        self.portrait_tiles.clear()
        self.photos.clear()
        self.tip()
        self.range.configure(text='Loading…')
        search, scene = self.filters
        if self.grouped.get():
            if self.group_scene is None:
                self.worker.invalidate()
                self.range.configure(text='No matching scenes')
                return
            scene = self.group_scene
        if self.performer:
            read = partial(self.catalogue.samples, self.performer, scene, self.offset, masks=self.show_masks.get())
        else:
            read = partial(self.catalogue.portraits, search, scene, self.offset)
        self.worker.request(read, self.show, self.failed)

    def failed(self, error):
        self.range.configure(text='Unable to load page.')
        self.status(str(error))

    def tip(self):
        text = (f'Performer {self.performer} · double-click to enlarge' if self.performer else
                'Select performers · double-click a portrait to inspect samples')
        if self.group_scene:
            text = f'Scene {self.group_scene} · ' + text
        if not self.performer and self.selected_samples:
            text += f' · {len(self.selected_samples)} inspector observations for labelling'
        self.title.configure(text=f'{text} · {len(self.selected)} selected')

    def show(self, result):
        cards, more = result
        self.prev.state(['!disabled' if self.offset else 'disabled'])
        self.next.state(['!disabled' if more else 'disabled'])
        empty = 'No matches'
        if self.performer:
            scene = self.group_scene or self.filters[1]
            empty = 'No current solver samples' + (f' in scene {scene}' if scene else '')
        self.range.configure(text=f' {self.offset+1}–{self.offset+len(cards)}' if cards else empty)
        for index, (key, caption, image) in enumerate(cards):
            value = tk.BooleanVar(self, key in self.selected)
            photo = ImageTk.PhotoImage(image, master=self) if image is not None else None
            self.photos.append((value, photo))
            if photo is None:
                caption += '\nNo retained image'
            tile = ttk.Checkbutton(self.tiles, text=caption, variable=value, image=photo, compound='top',
                                   style='SolverSample.Toolbutton' if self.performer else 'Toolbutton',
                                   command=partial(self.toggle, key, value))
            if not self.performer:
                self.portrait_tiles[key] = tile, caption
                self.mark_portrait(key)
            tile.grid(row=index//3, column=index%3, sticky='nsew', padx=2, pady=2)
            tile.bind('<Double-Button-1>', lambda _, k=key: self.activate(k))
            for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                tile.bind(event, self.wheel)

    def set_memberships(self, memberships, in_sets):
        self.memberships = memberships
        if self.in_sets != in_sets:
            self.in_sets = in_sets
            self.update_scene_labels()
        for performer in self.portrait_tiles:
            self.mark_portrait(performer)

    def mark_portrait(self, performer):
        tile, caption = self.portrait_tiles[performer]
        group = self.memberships.get(performer)
        tile.configure(text=f'{caption}\n✓ {group}' if group else caption)

    def wheel(self, event):
        down = event.num == 5 or event.delta < 0
        button = self.next if down else self.prev
        if not button.instate(['disabled']):
            button.invoke()
        return 'break'

    def toggle(self, key, value):
        if value.get():
            self.selected[key] = None
        else:
            self.selected.pop(key, None)
        if not self.performer:
            self.event_generate('<<SolverPerformerSelection>>')
        self.tip()

    def activate(self, key):
        if self.performer:
            self.zoom_worker.request(partial(self.catalogue.zoom, key, masks=self.show_masks.get()), self.zoom, self.failed)
        else:
            self.browse(key)
        return 'break'

    def zoom(self, image):
        window = tk.Toplevel(self)
        window.title('Observation preview')
        photo = ImageTk.PhotoImage(image, master=window)
        label = ttk.Label(window, image=photo)
        label.image = photo
        label.pack()

    def poll(self):
        self.scene_worker.poll()
        self.worker.poll()
        self.zoom_worker.poll()

    def close(self):
        self.scene_worker.close()
        self.worker.close()
        self.zoom_worker.close()
