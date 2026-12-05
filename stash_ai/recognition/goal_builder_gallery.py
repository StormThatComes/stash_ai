"""Paged portrait and sample picker. Tk holds images only for the visible page."""
from functools import partial
import tkinter as tk
from tkinter import ttk
from PIL import ImageTk

from .goal_builder_catalogue import PAGE
from .inspection_runtime import Worker


class Gallery(ttk.Frame):
    def __init__(self, parent, catalogue, status):
        super().__init__(parent, padding=4)
        self.catalogue, self.status = catalogue, status
        self.worker = Worker('solver-portraits')
        self.zoom_worker = Worker('solver-sample-preview')
        self.performer = None
        self.selected_people, self.selected_samples = {}, {}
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
            entry.bind('<Return>', lambda _: self.load(0))
        ttk.Button(bar, text='Filter', command=lambda: self.load(0)).pack(side='left')
        self.title = ttk.Label(self)
        self.title.pack(anchor='w', pady=4)
        self.tiles = ttk.Frame(self)
        self.tiles.pack(fill='both', expand=True)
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
        self.browse(None)

    @property
    def selected(self):
        return self.selected_samples if self.performer else self.selected_people

    def clear(self):
        self.selected.clear()
        self.selected_samples.clear()
        self.load(self.offset)

    def browse(self, performer, observations=()):
        self.performer = performer
        self.selected_samples = dict.fromkeys(observations)
        self.zoom_worker.invalidate()
        self.back.state(['!disabled' if performer else 'disabled'])
        self.load(0)

    def load(self, offset):
        self.offset = max(0, offset)
        self.next.state(['disabled'])
        self.prev.state(['disabled'])
        for widget in self.tiles.winfo_children():
            widget.destroy()
        self.photos.clear()
        self.tip()
        self.range.configure(text='Loading…')
        scene, search = self.scene.get().strip(), self.search.get().strip()
        if any(value and (not value.isascii() or not value.isdecimal()) for value in (scene, search)):
            self.worker.invalidate()
            self.range.configure(text='Use numeric IDs.')
            return
        if self.performer:
            read = partial(self.catalogue.samples, self.performer, scene, self.offset)
        else:
            read = partial(self.catalogue.portraits, search, scene, self.offset)
        self.worker.request(read, self.show, self.failed)

    def failed(self, error):
        self.range.configure(text='Unable to load page.')
        self.status(str(error))

    def tip(self):
        text = (f'Performer {self.performer} · select samples · double-click to enlarge' if self.performer else
                'Select performers · double-click a portrait to inspect samples')
        if not self.performer and self.selected_samples:
            text += f' · {len(self.selected_samples)} inspector observations for labelling'
        self.title.configure(text=f'{text} · {len(self.selected)} selected')

    def show(self, result):
        cards, more = result
        self.prev.state(['!disabled' if self.offset else 'disabled'])
        self.next.state(['!disabled' if more else 'disabled'])
        self.range.configure(text=f' {self.offset+1}–{self.offset+len(cards)}' if cards else ' No matches')
        for index, (key, caption, image) in enumerate(cards):
            value = tk.BooleanVar(self, key in self.selected)
            photo = ImageTk.PhotoImage(image, master=self) if image is not None else None
            self.photos.append((value, photo))
            tile = ttk.Checkbutton(self.tiles, text=caption if photo else caption+'\nNo retained image',
                                   variable=value, image=photo, compound='top', style='Toolbutton',
                                   command=partial(self.toggle, key, value))
            tile.grid(row=index//3, column=index%3, sticky='nsew', padx=2, pady=2)
            tile.bind('<Double-Button-1>', lambda _, k=key: self.activate(k))
            for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
                tile.bind(event, self.wheel)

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
        self.tip()

    def activate(self, key):
        if self.performer:
            self.zoom_worker.request(partial(self.catalogue.zoom, key), self.zoom, self.failed)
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
        self.worker.poll()
        self.zoom_worker.poll()

    def close(self):
        self.worker.close()
        self.zoom_worker.close()
