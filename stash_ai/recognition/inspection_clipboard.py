"""Copy the selected observation addresses using the platform's native Copy shortcut."""
from tkinter import TclError, ttk


class CopyObservationIDs(ttk.Button):
    def __init__(self, parent, source, selected_ids, report):
        super().__init__(parent, text='Copy observation ID', state='disabled', command=self.copy)
        self.selected_ids = selected_ids
        self.report = report
        source.bind('<<Copy>>', self.copy)

    def sync_selection(self, _event=None):
        ids = self.selected_ids()
        self.configure(text='Copy observation IDs' if len(ids) > 1 else 'Copy observation ID',
                       state='normal' if ids else 'disabled')

    def copy(self, _event=None):
        ids = self.selected_ids()
        if ids:
            try:
                self.clipboard_clear()
                self.clipboard_append(','.join(ids))
            except TclError as error:
                self.report(f'Could not copy to the clipboard: {error}')
            else:
                self.report(f'Copied observation ID: {ids[0]}' if len(ids) == 1
                            else f'Copied {len(ids)} observation IDs.')
        return 'break'
