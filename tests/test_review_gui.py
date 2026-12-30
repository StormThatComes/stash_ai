"""Exercise real Tcl variables, selection snapshots and ZIP worker callbacks without X11."""
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from tests.test_extended_review import Catalogue, example


class Control:
    def __init__(self,parent,**opts):
        self.opts=opts
        self.disabled=False

    def state(self,states):
        self.disabled='disabled' in states

    def pack(self,**kwargs):
        pass

    def configure(self,**opts):
        self.opts.update(opts)


def test_all_modes_and_private_cancellation(tmp_path,monkeypatch):
    tk=pytest.importorskip('tkinter')
    from stash_ai.recognition import goal_builder_window as gui
    cfg,plan=example(tmp_path)
    for name in ('Checkbutton','Button','Combobox','Label','Frame'):
        monkeypatch.setattr(gui.ttk,name,Control)
    root=tk.Tcl()
    builder=gui.GoalBuilder.__new__(gui.GoalBuilder)
    builder.window=root
    builder.plan=plan
    builder.catalogue=Catalogue(cfg)
    builder.message=tk.StringVar(root)
    pending=[]
    builder.export_worker=SimpleNamespace(request=lambda *args:pending.append(args))
    builder.export_controls(root)
    assert builder.mode_choice.opts['values']==('Standard','Extended','Replay')
    assert builder.export_mode.get()=='Standard' and builder.compare_toggle.disabled
    monkeypatch.setattr(gui.filedialog,'asksaveasfilename',lambda **kw:str(tmp_path/kw['initialfile']))
    monkeypatch.setattr(gui.messagebox,'askyesno',lambda *args,**kw:False)
    builder.export_mode.set('Replay')
    builder.export_review()
    assert not pending
    assert not (tmp_path/'fragmentation-private-replay.zip').exists()
    monkeypatch.setattr(gui.messagebox,'askyesno',lambda *args,**kw:True)
    builder.export_vtt.set(False)
    for mode in ('Standard','Extended','Replay'):
        builder.export_mode.set(mode)
        builder.export_review()
        assert builder.export_button.disabled
        job,done,_=pending.pop()
        builder.export_mode.set('Standard')
        done(job())
        assert not builder.export_button.disabled and builder.message.get().startswith('Exported')
        with ZipFile(builder.last_zip) as z:
            assert 'vtt.html' not in z.namelist()
            assert ('replay/measurements.jsonl' in z.namelist())==(mode=='Replay')
            assert ('comparison.json' in z.namelist())==(mode!='Standard')
    monkeypatch.setattr(gui.filedialog,'askopenfilename',lambda **kw:builder.last_zip)
    builder.choose_previous()
    assert builder.baseline()==builder.last_zip
    builder.reset_previous()
    builder.export_mode.set('Extended')
    assert builder.baseline() is None
