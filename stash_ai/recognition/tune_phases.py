"""Browse recorded phases together only when both visible histories line up."""
import tkinter as tk
from tkinter import ttk

from .detection_phase_timing import caption as timing_caption


def _titles(result):
    if result is None:
        return None
    history = result[2]
    return tuple(phase.title for phase in history.phases) if history is not None else ()


def _details(history, position):
    text = timing_caption(history, position)
    if history is not None and history.omitted:
        text += f' | history limit: {history.omitted} phases omitted'
    return text


class _PhaseBar(ttk.Frame):
    """One set of controls for A, B or the synchronized pair."""
    def __init__(self, navigation):
        super().__init__(navigation)
        self.navigation = navigation
        self.names = ()
        self.caption = tk.StringVar(self)
        self.value = tk.DoubleVar(self)
        header = ttk.Label(self, textvariable=self.caption, wraplength=900)
        header.grid(row=0, column=0, columnspan=5, sticky='w')
        self.bind('<Configure>', lambda event: header.configure(wraplength=max(1, event.width-6)))
        self.previous = ttk.Button(self, text='Previous phase', command=lambda: self.step(-1))
        self.previous.grid(row=1, column=0)
        self.slider = ttk.Scale(self, from_=0, to=0, variable=self.value, command=self.slide, state='disabled')
        self.slider.grid(row=1, column=1, sticky='ew', padx=8)
        self.next = ttk.Button(self, text='Next phase', command=lambda: self.step(1))
        self.next.grid(row=1, column=2)
        self.mesh = ttk.Button(self, text='Mesh', command=lambda: self.slide(self.mesh_index))
        self.mesh.grid(row=1, column=3, padx=(8, 0))
        self.final = ttk.Button(self, text='Final result', command=lambda: self.slide(self.last))
        self.final.grid(row=1, column=4, padx=(8, 0))
        self.columnconfigure(1, weight=1)
        self.slider.bind('<Left>', lambda _: self.step(-1))
        self.slider.bind('<Right>', lambda _: self.step(1))

    def configure_panels(self, names):
        self.names = names
        if not names:
            self.histories = []
            self.grid_remove()
            return
        self.grid()
        self.histories = [self.navigation.results[name][2] for name in names if name in self.navigation.results]
        self.last = len(self.histories[0].phases) if self.histories and self.histories[0] is not None else 0
        self.mesh_index = next((i for i in range(self.last)
                                if any(p.mesh is not None for h in self.histories for p in h.phases[i].people)), None)
        if self.mesh_index is None:
            # A rejected projection or an early skip is also an inspectable outcome.
            self.mesh_index = next((i for i in range(self.last) if self.histories[0].phases[i].title.startswith(
                ('Body mesh |', 'Contact Mesh skipped', 'Contact Mesh anatomy'))), None)
        self.slider.configure(to=self.last, state='normal' if self.last else 'disabled')
        self.refresh()

    def refresh(self):
        position = self.navigation.positions.get(self.names[0], 0)
        # Setting the variable does not invoke the scale command during a layout change.
        self.value.set(position)
        for button, enabled in ((self.previous, position > 0), (self.next, position < self.last),
                                (self.mesh, self.mesh_index is not None), (self.final, position < self.last)):
            button.state(['!disabled' if enabled else 'disabled'])
        label = 'Phase ' + '/'.join(self.names)
        if not self.histories:
            self.caption.set(f'{label}: run detection')
            return
        title = 'Final result' if position == self.last else self.histories[0].phases[position].title
        details = [_details(h, position) for h in self.histories]
        suffix = details[0]
        if len(details) == 2 and details[0] != details[1]:
            suffix = f' | A{details[0]} | B{details[1]}'
        self.caption.set(f'{label} {position+1}/{self.last+1}: {title}{suffix}')

    def slide(self, value):
        if not self.names or not self.last:
            return
        position = min(max(round(float(value)), 0), self.last)
        if position != self.navigation.positions[self.names[0]]:
            for name in self.names:
                self.navigation.positions[name] = position
                self.navigation.show(name)
            self.refresh()

    def step(self, amount):
        if self.names:
            self.slide(self.navigation.positions.get(self.names[0], 0) + amount)
        return 'break'


class PhaseNavigation(ttk.Frame):
    def __init__(self, parent, images):
        super().__init__(parent)
        self.images = images
        self.results = {}
        self.positions = {}
        self.comparing = False
        self.columnconfigure(0, weight=1)
        self.bars = {name: _PhaseBar(self) for name in ('A', 'B')}
        for row, bar in enumerate(self.bars.values()):
            bar.grid(row=row, column=0, sticky='ew')
        ttk.Label(self, text='Step measures time since the previous phase. Total counts shared batch work once.',
                  wraplength=900).grid(row=2, column=0, sticky='w')
        self.refresh()

    def compare(self, enabled):
        self.comparing = enabled
        self.refresh()

    def clear(self, name):
        self.results.pop(name, None)
        self.positions.pop(name, None)
        self.refresh()

    def set_result(self, name, result, source):
        history = getattr(result, 'phases', None)
        self.results[name] = result, source, history
        self.positions[name] = len(history.phases) if history is not None else 0
        self.refresh(new=name)
        self.show(name)

    def refresh(self, *, new=None):
        # Compare ordered titles, including repeated attempts, never settings, pixels or timings.
        shared = self.comparing and _titles(self.results.get('A')) == _titles(self.results.get('B'))
        if shared and self.positions:
            # Keep the existing panel in place on a retry. On re-entry to A/B, follow A.
            leader, follower = ('B', 'A') if new == 'A' else ('A', 'B')
            if self.positions[follower] != self.positions[leader]:
                self.positions[follower] = self.positions[leader]
                if new is None:
                    self.show(follower)
        self.bars['A'].configure_panels(('A', 'B') if shared else ('A',))
        self.bars['B'].configure_panels(('B',) if self.comparing and not shared else ())

    def show(self, name):
        from .detection_point_hover import targets, face_targets, draw_rejected
        from .detection_point_details import final_people
        result, source, history = self.results[name]
        position = self.positions[name]
        if history is not None and position < len(history.phases):
            image = history.render(source, position)
            caption = f'Phase {position+1}/{len(history.phases)+1}: {history.phases[position].title}'
            phase = history.phases[position]
            points = targets(phase.people, phase.title, source.size)
        else:
            image, record = result
            people = final_people(record, history)
            points = targets(people, 'Final result', source.size) + face_targets(record)
            if any(point.rejected for point in points):
                image = image.copy()
                draw_rejected(image, people, source.size)
            matches = sum(face['person_index'] is not None for face in record['faces'])
            caption = (f"Final result | Faces: {len(record['faces'])}    People: {len(record['people'])}"
                       f'    Matched faces: {matches}')
            if record.get('sharpness_preview'):
                from .tune_sharpness import caption as sharpness_caption
                caption += '\n' + sharpness_caption(record['sharpness_preview'])
        self.images.show(name, image, caption + timing_caption(history, position), points=points)
