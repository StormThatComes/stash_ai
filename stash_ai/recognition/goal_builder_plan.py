"""Editable solver goals and their portable, versioned draft representation."""
from argparse import ArgumentTypeError
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import tempfile

from .cli import RecognitionParser, parser, scene_intervals, stash_id


class BuilderParser(RecognitionParser):
    def error(self, message):
        raise ValueError(message)


OPTIONS = {
    'goal-policy': 'Goal policy', 'physical-pair': 'Pairs FACE:BODY (space separated)',
    'include-performer-track': 'Tracks PERFORMER:BODY (spaces)',
    'solver-validation': 'Holdout validation JSON',
    'max-outside-coverage-loss': 'Max outside coverage loss',
    'max-outside-split-pairs': 'Max outside split pairs',
    'max-outside-joined-pairs': 'Max outside joined pairs',
    'max-new-outsider-observations': 'Max new outside observations',
    'max-trials': 'Total trial budget', 'solver-cpus': 'CPU budget', 'solver-trials': 'Parallel trials',
    'solver-memory-mb': 'Memory budget (MiB)', 'checkpoint': 'Checkpoint', 'output': 'JSON report',
    'yaml-output': 'Output YAML', 'yaml-mode': 'YAML export mode',
}


@dataclass
class Group:
    members: list[str]
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    excluded_scenes: list[str] = field(default_factory=list)

    @property
    def has_labels(self):
        return bool(self.include or self.exclude or self.excluded_scenes)


@dataclass
class Plan:
    groups: list[Group] = field(default_factory=list)
    splits: dict[str, list[str]] = field(default_factory=dict)
    options: dict[str, str] = field(default_factory=dict)
    goal_first: bool = False
    resume: bool = False
    complete_cast_scenes: str = ''

    @property
    def cast_ranges(self):
        return scene_intervals(self.complete_cast_scenes) if self.complete_cast_scenes else []

    def set_cast_scenes(self, text):
        if not isinstance(text, str):
            raise ValueError('Complete cast scenes must be a list of IDs or ranges.')
        text = text.strip()
        try:
            intervals = scene_intervals(text) if text else []
        except (ArgumentTypeError, ValueError) as error:
            raise ValueError(f'Invalid complete cast scenes: {error}') from error
        self._store_cast_ranges(intervals)

    def toggle_cast_scene(self, scene, enabled):
        scene = int(scene)
        intervals = self.cast_ranges
        if enabled:
            intervals.append((scene, scene))
        else:
            remaining = []
            for start, end in intervals:
                if not start <= scene <= end:
                    remaining.append((start, end))
                else:
                    if start < scene:
                        remaining.append((start, scene-1))
                    if scene < end:
                        remaining.append((scene+1, end))
            intervals = remaining
        self._store_cast_ranges(intervals)

    def _store_cast_ranges(self, intervals):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = merged[-1][0], max(end, merged[-1][1])
            else:
                merged.append((start, end))
        self.complete_cast_scenes = ','.join(str(a) if a == b else f'{a}-{b}' for a, b in merged)

    def add_members(self, members, target=None, *, move=False):
        members = list(dict.fromkeys(members))
        if not members:
            raise ValueError('Select performer portraits first.')
        for performer in members:
            if performer in self.splits:
                raise ValueError(f'Performer {performer} already has a split goal.')
            if not move and any(performer in g.members for g in self.groups if g is not target):
                raise ValueError(f'Performer {performer} already belongs to a merge group. Use Move to group.')
        if move and any(g is not target and g.has_labels and set(g.members) <= set(members) for g in self.groups):
            raise ValueError('Remove this group’s labels before moving its last member.')
        if target is None:
            target = Group([])
            self.groups.append(target)
        if move:
            for group in self.groups.copy():
                if group is not target:
                    group.members = [p for p in group.members if p not in members]
                    if not group.members:
                        self.groups.remove(group)
        target.members.extend(p for p in members if p not in target.members)
        return target

    def group_for(self, performer):
        return next((g for g in self.groups if performer in g.members), None)

    def exclude_scene(self, performer, scene):
        try:
            scene = stash_id(scene.strip())
        except (ArgumentTypeError, ValueError) as error:
            raise ValueError('Enter a positive Stash scene ID.') from error
        group = self.group_for(performer) or self.add_members([performer])
        if scene not in group.excluded_scenes:
            group.excluded_scenes.append(scene)

    def add_split(self, performer, examples):
        if any(performer in group.members for group in self.groups):
            raise ValueError(f'Performer {performer} already belongs to a merge group.')
        values = self.splits.get(performer, []) + list(examples)
        self.splits[performer] = list(dict.fromkeys(values))

    def label(self, group, kind, observations):
        if not observations:
            raise ValueError('Select observations to label.')
        if any(oid in getattr(group, 'exclude' if kind == 'include' else 'include') for oid in observations):
            raise ValueError('An observation cannot be included and excluded in the same group.')
        if kind == 'include' and any(set(observations).intersection(g.include) for g in self.groups if g is not group):
            raise ValueError('An observation cannot belong to two separate merge groups.')
        values = getattr(group, kind)
        values.extend(oid for oid in observations if oid not in values)

    def arguments(self, context):
        args = ['report-merge', '--solve', '--faces-db', context['database'], '--scope', context['scope']]
        if context['yaml']:
            args.extend(('--face-config', context['yaml']))
        for group in self.groups:
            args.extend(('--performer-set', ','.join(group.members)))
            for scene in group.excluded_scenes:
                args.extend(('--exclude-performer-scene', f'{group.members[0]}:{scene}'))
            for kind in ('include', 'exclude'):
                for oid in getattr(group, kind):
                    args.extend((f'--{kind}-performer-observation', f'{group.members[0]}:{oid}'))
        for performer, examples in self.splits.items():
            value = performer + (':' + ','.join(examples) if examples else '')
            args.extend(('--split-performer', value))
        if self.complete_cast_scenes:
            args.extend(('--complete-cast-scenes', self.complete_cast_scenes))
        for key, value in self.options.items():
            if value:
                repeat = key in ('physical-pair', 'include-performer-track')
                for item in value.split() if repeat else [value]:
                    if repeat and (item.count(':') != 1 or not all(item.split(':'))):
                        raise ValueError(f'Expected two identifiers separated by a colon for {key}.')
                    args.extend(('--' + key, item))
        if self.goal_first:
            args.append('--solver-goal-first')
        if self.resume:
            args.append('--resume')
        return args

    def save(self, path, context, *, fingerprints=None):
        path = Path(path)
        if path.resolve() in {Path(value).resolve() for value in (context['database'], context['yaml']) if value}:
            raise ValueError('Choose a separate JSON file for the draft.')
        # Replace only after a complete write to a sibling file, including on Windows.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as out:
                temporary = Path(out.name)
                data = dict(version=1, context=context, **asdict(self))
                if fingerprints is not None:
                    data['label_fingerprints'] = fingerprints
                json.dump(data, out, indent=2)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def read(cls, path, context, *, rebind=None):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(data, dict) or data.get('version') != 1 or data.get('context') != context:
            raise ValueError('Open a version 1 draft for this database, input YAML and Stash scope.')
        def strings(value):
            if not isinstance(value, list) or not all(isinstance(s, str) and s for s in value):
                raise ValueError('Invalid draft list.')
            return value
        def performer(value):
            if not isinstance(value, str) or not re.fullmatch('[1-9][0-9]*', value):
                raise ValueError('Invalid performer ID in draft.')
            return value
        result = cls()
        try:
            for item in data['groups']:
                result.add_members([performer(p) for p in strings(item['members'])])
                for kind in ('include', 'exclude'):
                    if values := strings(item[kind]):
                        result.label(result.groups[-1], kind, values)
                for scene in strings(item.get('excluded_scenes', [])):
                    result.exclude_scene(result.groups[-1].members[0], scene)
            for key, values in data['splits'].items():
                result.add_split(performer(key), strings(values))
            options = data['options']
            if not isinstance(options, dict) or any(k not in OPTIONS or not isinstance(v, str) for k,v in options.items()):
                raise ValueError('Unknown or invalid solver option.')
            result.options = options
            result.set_cast_scenes(data.get('complete_cast_scenes', ''))
            for key in ('goal_first', 'resume'):
                if type(data[key]) is not bool:
                    raise ValueError('Invalid solver switch.')
                setattr(result, key, data[key])
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError('Invalid solver draft structure.') from error
        if rebind and 'label_fingerprints' in data:
            rebind(result, data['label_fingerprints'])
        return result


def command(args, shell):
    tokens = ['python', 'stash_ai.py', 'recognition', *args]
    if shell == 'Bash':
        return shlex.join(tokens)
    # PowerShell also recognizes typographic single quotes as quote delimiters.
    def quote(token):
        if re.fullmatch(r'[A-Za-z0-9_./:-]+', token):
            return token
        return "'" + re.sub(r"['\u2018-\u201b]", lambda m: "'" + m[0], token) + "'"
    return ' '.join(map(quote, tokens))


def command_parser():
    return parser(parser_class=BuilderParser)
