from stash_ai.recognition.cli import parser
from stash_ai.recognition.identity_inspection import IdentityReader
from stash_ai.recognition.performer_inspection import summary
from tests.test_recognition_identity_inspector import scene_fixture


def test_performer_summary_matches_current_accepted_pages(tmp_path):
    config, person = scene_fixture(tmp_path)
    before = config.database.read_bytes()
    reader = IdentityReader(config, performer_id='900')
    result = summary(reader)
    rows, _ = reader.page(accepted_only=True)
    assert result['observations'] == len(rows) == 7
    assert result['scenes'] == 2
    assert result['person']['id'] == person
    assert config.database.read_bytes() == before
    assert parser().parse_args(['inspect-performer','--performer-id','900','--offline']).offline


def test_desktop_performer_graph_navigation_and_shutdown(tmp_path):
    import gc
    import json
    import os
    import time
    from types import SimpleNamespace
    import pytest
    tk=pytest.importorskip('tkinter')
    try: root=tk.Tk()
    except tk.TclError:
        if os.environ.get('STASH_AI_DESKTOP_TEST'):raise
        pytest.skip('No graphical desktop')
    from stash_ai.recognition.performer_window import PerformerInspector
    from stash_ai.recognition.inspection_graph_window import GraphWindow
    from stash_ai.recognition.database import FaceDatabase
    config,person=scene_fixture(tmp_path)
    with FaceDatabase(config.database) as state:
        db = state.connection
        target, witness = db.execute("SELECT id,payload FROM candidates WHERE person=? AND status='accepted' "
                                     "ORDER BY rowid LIMIT 2", (person,)).fetchall()
        payload = json.loads(target['payload'])
        medoid = json.loads(witness['payload'])['observation']
        payload.update(reason='anchor_view_identity', anchor_view=dict(medoid=medoid, support_ids=[medoid]))
        db.execute('UPDATE candidates SET payload=? WHERE id=?', (json.dumps(payload), target['id']))
        db.commit()
    ui=PerformerInspector(root,IdentityReader(config,identity_id=person),'Test')
    def wait(predicate):
        deadline=time.monotonic()+8
        while not predicate() and time.monotonic()<deadline:
            root.update();time.sleep(.01)
        assert predicate(), ui.status.get()
    def text_items(graph):
        return {item: graph.canvas.itemcget(item, 'text') for item in graph.item_nodes
                if graph.canvas.type(item) == 'text'}
    try:
        wait(lambda:bool(ui.rows) and ui.summary_data is not None)
        assert ui.summary_data['observations']==7
        item = next(iter(ui.rows))
        ui.listing.selection_set(item)
        root.update()
        ui.copy_ids_button.invoke()
        address = ui.rows[item]['id']
        assert root.clipboard_get() == address
        ui.listing.selection_set(ui.listing.parent(item))
        root.update()
        assert ui.copy_ids_button.instate(['disabled'])
        ui.listing.event_generate('<<Copy>>')
        assert root.clipboard_get() == address
        graph=GraphWindow(ui);ui.visual_windows.append(graph)
        wait(lambda:graph.graph is not None)
        assert graph.graph['total']==7
        assert not graph.loading and len(graph.thumbnail_images)==7
        assert graph.thumbnail_items  # Collapsed groups show labelled samples.
        view_group = next(n['id'] for n in graph.nodes.values() if n.get('label') == 'View matches')
        def group_labels():
            return {label for item, label in text_items(graph).items() if graph.item_nodes[item] == view_group}
        assert group_labels() == {'View ×1', 'Anchor ×1', 'View matches · sample'}
        images=dict(graph.thumbnail_images)
        graph.show_thumbnails.set(False);graph.rebuild()
        assert not graph.thumbnail_items
        assert group_labels() == {'View ×1', 'Anchor ×1', 'View matches'}
        graph.expand_all()
        assert {'View', 'Anchor', 'Auxiliary'} <= set(text_items(graph).values())
        graph.collapse_all()
        graph.show_thumbnails.set(True);graph.rebuild()
        assert graph.thumbnail_images==images
        graph.refresh()
        assert graph.loading
        graph.cancel_loading()
        assert not graph.loading and graph.thumbnail_images==images
        assert graph.graph['total']==7
        graph.expand_all();graph.pause();graph.fit()
        assert {'View', 'Anchor', 'Auxiliary'} <= set(text_items(graph).values())
        target = next(n for n in graph.nodes.values() if n.get('state') == 'anchor')
        graph.highlight = {target['id']}
        graph.draw()
        badge = next(item for item, label in text_items(graph).items()
                     if label == 'Anchor' and graph.item_nodes[item] == target['id'])
        graph.canvas.tag_raise(badge)  # Exercise double-clicking the label even if two nodes overlap.
        x, y = graph.canvas.coords(badge)
        click = SimpleNamespace(x=round(x), y=round(y))
        graph.press(click)
        graph.release(click)
        assert graph.copy_ids_button.instate(['!disabled'])
        graph.canvas.event_generate('<<Copy>>')
        assert root.clipboard_get() == target['observation']
        graph.activate(click)
        wait(lambda:ui.current_row is not None and ui.current_row['id']==target['observation'] and ui.detail_data is not None)
        graph.collapse_all()
        assert graph.copy_ids_button.instate(['disabled'])
        graph.refresh()
        wait(lambda:not graph.loading and graph.worker.future is None)
        assert graph.thumbnail_items
        graph.refresh()  # Closing also cancels a load before any completion arrives.
        graph.close();graph.close()
        assert graph not in ui.visual_windows
    finally:
        ui.close();root.destroy();del ui,root;gc.collect()


def test_solver_builder_shares_inspector_goals_and_copies_validated_command(tmp_path, monkeypatch):
    import gc
    import os
    import time
    import shlex
    import yaml
    import pytest
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        if os.environ.get('STASH_AI_DESKTOP_TEST'):
            raise
        pytest.skip('No graphical desktop')
    from stash_ai.recognition.goal_builder_window import open_for, filedialog
    from stash_ai.recognition.performer_window import PerformerInspector
    from tests.test_recognition_observation_exclusions import linked_fixture
    config, faces, _, _ = linked_fixture(tmp_path)
    config.source_path.write_text(yaml.safe_dump({**config.data, 'version': 1}))
    ui = PerformerInspector(root, IdentityReader(config, performer_id='900', scope='scope'), '900')
    def wait(predicate):
        deadline = time.monotonic() + 8
        while not predicate() and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert predicate()
    try:
        wait(lambda: ui.summary_data and ui.rows)
        ui.open_builder()
        builder = open_for(root, config, 'scope')
        assert builder.gallery.performer == '900'
        wait(lambda: len(builder.gallery.tiles.winfo_children()) == 3)
        builder.gallery.clear()
        wait(lambda: len(builder.gallery.tiles.winfo_children()) == 3)
        for tile in builder.gallery.tiles.winfo_children()[:2]:
            tile.invoke()
        builder.edit(builder.examples)
        assert builder.plan.splits['900'] == faces[:2]
        from stash_ai.recognition.performer_window import open_window
        from stash_ai.recognition.scene_window import SceneInspector
        from stash_ai.recognition.scene_inspection import SceneReader
        child = open_window(ui, SceneInspector, SceneReader(config, '2', scope='scope'))
        wait(lambda: child.merge_groups)
        child.open_builder()
        child.compare_performers()
        comparison = child.merge_window
        from stash_ai.recognition.inspection_pair_evidence import find_identity
        comparison.set_b(find_identity(child.reader, 'scope', '902'))
        comparison.add_goal.invoke()
        assert open_for(child.root, config, 'scope') is builder
        assert builder.plan.groups[0].members == ['901', '902']
        member = 'g0-members-901'
        assert builder.tree.selection() == (member,)
        assert 'member' in builder.tree.item(member, 'tags')
        assert '✓' in builder.tree.item(member, 'text')
        wait(lambda: builder.copy_button.instate(['!disabled']))
        builder.shell.set('Bash')
        builder.refresh()
        wait(lambda: builder.copy_button.instate(['!disabled']))
        builder.copy_button.invoke()
        wait(lambda: builder.message.get().startswith('Copied'))
        parsed = parser().parse_args(shlex.split(root.clipboard_get())[3:])
        assert parsed.performer_set == [['901','902']]
        assert parsed.split_performer == [('900', tuple(faces[:2]))]
        from zipfile import ZipFile
        review = tmp_path / 'fragmentation.zip'
        monkeypatch.setattr(filedialog, 'asksaveasfilename', lambda **_: str(review))
        builder.export_button.invoke()
        assert builder.export_button.instate(['disabled'])
        wait(lambda: builder.export_button.instate(['!disabled']))
        assert builder.message.get().startswith('Exported'), builder.message.get()
        with ZipFile(review) as archive:
            assert 'goals.json' in archive.namelist()
            assert 'effective.json' not in archive.namelist()
        assert builder.mode_choice.instate(['readonly'])
        assert builder.export_mode.get()=='Standard'
        builder.mode_choice.current(1)
        assert builder.export_mode.get()=='Extended' and builder.baseline()==str(review)
        extended=tmp_path/'extended.zip'
        monkeypatch.setattr(filedialog,'asksaveasfilename',lambda **_:str(extended))
        builder.export_button.invoke()
        wait(lambda: builder.export_button.instate(['!disabled']))
        assert builder.message.get().startswith('Exported'), builder.message.get()
        with ZipFile(extended) as archive:
            assert 'comparison.json' in archive.namelist() and 'effective.json' in archive.namelist()
        builder.mode_choice.current(2)
        assert builder.export_mode.get()=='Replay'
        with monkeypatch.context() as patch:
            patch.setattr('tkinter.messagebox.askyesno',lambda *args,**kwargs:False)
            builder.export_button.invoke()
            assert builder.export_button.instate(['!disabled']) and builder.last_zip==str(extended)
        builder.mode_choice.current(0)
        draft = tmp_path / 'draft.json'
        monkeypatch.setattr(filedialog, 'asksaveasfilename', lambda **_: str(draft))
        monkeypatch.setattr(filedialog, 'askopenfilename', lambda **_: str(draft))
        builder.save()
        builder.open_draft()
        assert builder.plan.splits['900'] == faces[:2]
        gallery = builder.gallery
        gallery.browse(None, scene='')
        wait(lambda: '902' in gallery.portrait_tiles)
        def tile(performer):
            return gallery.portrait_tiles[performer][0]
        assert '✓ Merge 1' in tile('901').cget('text')
        assert '✓ Split' in tile('900').cget('text')
        builder.tree.selection_set('g0')
        tile('902').invoke()
        assert '▶' in builder.tree.item('g0-members-902', 'text')
        assert builder.tree.selection() == ('g0',)
        builder.tree.selection_set('g0-members-902')
        builder.edit(builder.remove)
        assert '✓' not in tile('902').cget('text') and tile('902').instate(['selected'])
        builder.edit(builder.merge)
        wait(lambda: '902' in gallery.portrait_tiles)
        assert '✓ Merge 2' in tile('902').cget('text')
        assert builder.tree.selection() == ('g1-members-902',)
        tile('902').invoke()
        builder.tree.selection_set('g0')
        builder.edit(builder.move)
        wait(lambda: '902' in gallery.portrait_tiles)
        assert '✓ Merge 1' in tile('902').cget('text')
        assert builder.tree.selection() == ('g0-members-902',)
        gallery.scene.set('1')
        gallery.apply_filters()
        wait(lambda: set(gallery.portrait_tiles) == {'900'})
        gallery.scene.set('2')  # Editing the filter alone must not change what a displayed tile opens.
        gallery.activate('900')
        wait(lambda: len(gallery.tiles.winfo_children()) == 3)
        builder.inspect_goal(None)  # A plan member opens across scenes even if the portrait filter differs.
        wait(lambda: gallery.performer == '902' and len(gallery.tiles.winfo_children()) == 3)
        builder.save()
        builder.close()
    finally:
        ui.close()
        root.destroy()
        gc.collect()


def test_builder_groups_scenes_and_copies_cast_and_performer_exclusions(tmp_path, monkeypatch):
    import os
    import shlex
    import time
    import pytest
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        if os.environ.get('STASH_AI_DESKTOP_TEST'):
            raise
        pytest.skip('No graphical desktop')
    from stash_ai.recognition.goal_builder_window import Catalogue, GoalBuilder, simpledialog
    from tests.test_recognition_goal_builder import masked_fixture
    from PIL import ImageTk
    config, _, bodies, _ = masked_fixture(tmp_path)
    builder = GoalBuilder(root, Catalogue(config))
    gallery = builder.gallery

    def wait(predicate):
        deadline = time.monotonic() + 8
        while not predicate() and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert predicate(), builder.message.get()

    try:
        wait(lambda: len(gallery.portrait_tiles) == 3)
        assert not gallery.grouped.get()
        assert not gallery.mask_button.winfo_manager()
        gallery.grouped.set(True)
        gallery.reload_groups()
        wait(lambda: set(gallery.portrait_tiles) == {'900'})
        assert gallery.groups_list.get(0, 'end') == ('1 · 0/1', '2 · 0/1', '3 · 0/1')
        gallery.portrait_tiles['900'][0].invoke()
        gallery.cast_button.invoke()
        assert builder.plan.complete_cast_scenes == '1'
        assert gallery.groups_list.get(0, 'end') == ('✓ 1 · 0/1', '2 · 0/1', '3 · 0/1')
        assert gallery.groups_list.curselection() == (0,)
        gallery.groups_list.selection_clear(0, 'end')
        gallery.groups_list.selection_set(1)
        gallery.groups_list.event_generate('<<ListboxSelect>>')
        wait(lambda: set(gallery.portrait_tiles) == {'901'})
        assert not gallery.cast_checked.get()
        gallery.portrait_tiles['901'][0].invoke()
        builder.edit(builder.merge)
        assert builder.plan.groups[0].members == ['900','901']
        assert gallery.groups_list.get(0, 'end') == ('✓ 1 · 1/1', '2 · 1/1', '3 · 0/1')
        def accept_current_scene(title, prompt, *, initialvalue, parent):
            assert '900, 901' in prompt and initialvalue == '2'
            return initialvalue
        monkeypatch.setattr(simpledialog, 'askstring', accept_current_scene)
        builder.exclude_scene_button.invoke()
        assert builder.tree.item('g0-excluded_scenes-2', 'text') == 'Excluded from scene 2'
        monkeypatch.setattr(simpledialog, 'askstring', lambda *args, **kwargs: '1-3')
        builder.edit_cast_scenes()
        assert gallery.cast_checked.get()
        assert gallery.groups_list.get(0, 'end') == ('✓ 1 · 1/1', '✓ 2 · 1/1', '✓ 3 · 0/1')
        assert gallery.groups_list.curselection() == (1,)
        gallery.activate('901')
        wait(lambda: gallery.group_scene == '2' and len(gallery.tiles.winfo_children()) == 3)
        assert gallery.groups_list.get(0, 'end') == ('✓ 2 · 1/1',)
        assert gallery.mask_button.winfo_manager() and not gallery.show_masks.get()
        gallery.tiles.winfo_children()[0].invoke()
        gallery.mask_button.invoke()
        wait(lambda: len(gallery.photos) == 3)
        assert gallery.group_scene == '2' and list(gallery.selected_samples) == [bodies[1][0]]
        assert gallery.photos[0][0].get()
        assert ImageTk.getimage(gallery.photos[0][1]).getpixel((0, 0))[1] > 0
        gallery.activate(bodies[1][0])
        wait(lambda: any(isinstance(w, tk.Toplevel) for w in gallery.winfo_children()))
        preview = next(w for w in gallery.winfo_children() if isinstance(w, tk.Toplevel))
        assert ImageTk.getimage(preview.winfo_children()[0].image).getpixel((0, 0))[1] > 0
        preview.destroy()
        gallery.mask_button.invoke()
        wait(lambda: len(gallery.photos) == 3)
        assert gallery.photos[0][0].get()
        assert ImageTk.getimage(gallery.photos[0][1]).getpixel((0, 0))[1] == 0
        gallery.cast_button.invoke()
        assert gallery.groups_list.get(0, 'end') == ('2 · 1/1',)
        gallery.browse(None)
        wait(lambda: gallery.group_scene == '2' and set(gallery.portrait_tiles) == {'901'})
        assert not gallery.mask_button.winfo_manager()
        assert gallery.groups_list.get(0, 'end') == ('✓ 1 · 1/1', '2 · 1/1', '✓ 3 · 0/1')
        gallery.grouped.set(False)
        gallery.reload_groups()
        wait(lambda: len(gallery.portrait_tiles) == 3)
        assert builder.plan.complete_cast_scenes == '1,3'
        gallery.portrait_tiles['902'][0].invoke()
        monkeypatch.setattr(simpledialog, 'askstring', lambda *args, **kwargs: None)
        gallery.exclude_scene_button.invoke()
        assert len(builder.plan.groups) == 1
        monkeypatch.setattr(simpledialog, 'askstring', lambda *args, **kwargs: '1')
        gallery.exclude_scene_button.invoke()
        assert builder.plan.groups[1].members == ['902']
        builder.tree.selection_set('g1-excluded_scenes-1')
        builder.edit(builder.remove)
        assert builder.plan.groups[1].excluded_scenes == []
        assert '--exclude-performer-scene 902:1' not in builder.command_text
        gallery.exclude_scene_button.invoke()
        builder.shell.set('Bash')
        builder.refresh()
        wait(lambda: builder.copy_button.instate(['!disabled']))
        builder.copy_button.invoke()
        wait(lambda: builder.message.get().startswith('Copied'))
        parsed = parser().parse_args(shlex.split(root.clipboard_get())[3:])
        assert parsed.complete_cast_scenes == [(1,1),(3,3)]
        assert parsed.exclude_performer_scene == [('900', '2'), ('902', '1')]
    finally:
        root.destroy()


def test_builder_opens_label_owner_and_highlights_draft_warnings(tmp_path, monkeypatch):
    import os
    import time
    import pytest
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        if os.environ.get('STASH_AI_DESKTOP_TEST'):
            raise
        pytest.skip('No graphical desktop')
    from stash_ai.recognition.builder_labels import freeze
    from stash_ai.recognition.goal_builder_plan import Group, Plan
    from stash_ai.recognition.goal_builder_window import Catalogue, GoalBuilder, filedialog, messagebox
    from tests.test_recognition_goal_builder import PAGE, add_second_scene_samples, masked_fixture
    config, faces, bodies, people = masked_fixture(tmp_path)
    extra = add_second_scene_samples(config, faces[0], people[0])
    builder = GoalBuilder(root, Catalogue(config))
    gallery, tree = builder.gallery, builder.tree
    path = tmp_path / 'draft.json'
    warnings = []
    monkeypatch.setattr(filedialog, 'askopenfilename', lambda **_: str(path))
    monkeypatch.setattr(messagebox, 'showwarning', lambda _, text, **kw: warnings.append(text))

    def wait(predicate):
        deadline = time.monotonic() + 8
        while not predicate() and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert predicate(), builder.message.get()

    try:
        plan = Plan(groups=[Group(['901'], include=[bodies[0][1], 'missing-a'],
                                  exclude=[extra[-1], 'missing-b'])], splits={'902': []})
        plan.save(path, builder.catalogue.context, fingerprints=freeze(plan, builder.catalogue))
        gallery.grouped.set(True)
        builder.open_draft()
        wait(lambda: gallery.group_scene == '1' and gallery.portrait_tiles)
        assert len(warnings) == 1 and '2 labels' in warnings[0]
        assert gallery.groups_list.get(0, 'end') == ('1 · 0/1', '2 · 1/2', '3 · 0/1')
        builder.refresh()
        assert 'review' in tree.item('g0-include-missing-a', 'tags')
        assert 'review' in tree.item('g0-exclude-missing-b', 'tags')
        assert tree.item('g0-exclude-missing-b', 'text') == '! Exclude missing-b'
        target = 'g0-exclude-' + extra[-1]
        assert 'review' not in tree.item(target, 'tags')

        # A real double click must leave the exclusion selected and open its owner outside the group.
        root.update()
        x, y, width, height = tree.bbox(target)
        gallery.scene.set('1')
        gallery.apply_filters()  # The pending list must not override a jump to scene 2.
        for _ in range(2):
            for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
                tree.event_generate(event, x=x + width//2, y=y + height//2)
        wait(lambda: gallery.group_scene == '2' and gallery.offset == PAGE and gallery.photos)
        assert tree.selection() == (target,)
        assert gallery.performer == '900' and gallery.groups_list.curselection() == (1,)
        assert gallery.filters == ('', '')
        assert gallery.groups_list.get(1) == '2 · 1/2'
        assert list(gallery.selected_samples) == [extra[-1]] and gallery.photos[0][0].get()
        assert builder.plan == plan

        gallery.grouped.set(False)
        gallery.reload_groups()
        tree.selection_set('g0-include-' + bodies[0][1])
        builder.inspect_goal(None)
        wait(lambda: list(gallery.selected_samples) == [faces[1]] and gallery.photos)
        assert gallery.photos[1][0].get()
        tree.selection_set('g0-exclude-missing-b')
        builder.inspect_goal(None)
        wait(lambda: 'missing-b' in builder.message.get())
        assert gallery.performer == '900' and list(gallery.selected_samples) == [faces[1]]
        builder.edit(builder.remove)
        assert builder.review_ids == {'missing-a'}
        tree.selection_set('g0')
        builder.edit(builder.remove)
        assert not builder.review_ids
        gallery.grouped.set(True)
        gallery.reload_groups()
        wait(lambda: gallery.group_scene == '1')
        assert gallery.groups_list.get(1) == '2 · 0/2'
    finally:
        root.destroy()
