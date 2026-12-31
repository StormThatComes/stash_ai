"""Explicit finite recognition and retained-identity portrait refresh commands."""
import argparse
from pathlib import Path
from uuid import UUID

from .config import load
from stash_ai.byte_units import mb_argument


def stash_id(value):
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise argparse.ArgumentTypeError('ID must be a positive Stash integer ID')
    return str(int(value))


def scene_range(value):
    parts = value.split('-')
    if len(parts) != 2:
        raise argparse.ArgumentTypeError('Expected START-END with positive Stash integer IDs')
    start, end = (int(stash_id(part.strip())) for part in parts)
    if start > end:
        raise argparse.ArgumentTypeError('Scene range START must be less than or equal to END')
    return start, end


def scene_intervals(value):
    intervals = []
    for token in value.split(','):
        token = token.strip()
        if '-' in token:
            intervals.append(scene_range(token))
        else:
            scene = int(stash_id(token))
            intervals.append((scene, scene))
    return intervals


class RecognitionParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        result = super().parse_args(args, namespace)
        if result.command == 'contact-review':
            if result.link_retained != (result.scene_id is not None):
                self.error('Reviewed VTT comparison requires --link-retained and --scene-id together.')
            if not result.link_retained and (result.faces_db or result.face_config):
                self.error('Offline contact review cannot use a database or configuration.')
        if result.command == 'estimate-capacity':
            import math
            if any(getattr(result,k)<=0 for k in ('target_scenes','cues_per_scene','sample_scenes')):
                self.error('Capacity scene and cue counts must be positive.')
            values=[result.positive_fraction,result.faces_per_cue,result.bodies_per_cue,result.sqlite_overhead]
            extra = (result.other_faces_per_cue, result.other_bodies_per_cue)
            if (extra[0] is None) != (extra[1] is None):
                self.error('Set both --other-faces-per-cue and --other-bodies-per-cue or omit both.')
            values.extend(v for v in extra if v is not None)
            if not all(math.isfinite(v) and v>=0 for v in values) or not 0<=result.positive_fraction<=1 or result.sqlite_overhead<1:
                self.error('Capacity rates must be finite/nonnegative, fraction in 0..1, overhead >=1.')
            if result.sample_scenes>256:self.error('--sample-scenes must be at most 256.')
        if result.command == 'run':
            if not (result.scene_id or result.scene_range or result.all_scenes):
                self.error('recognition run requires --scene-id, --scene-range or --all-scenes')
            if result.all_scenes and result.scene_range:
                self.error('--scene-range cannot be combined with --all-scenes')
            if result.contact_cue is not None or result.contact_output is not None:
                if (not result.contact_output or not result.contact_cue or
                        not 2 <= len(result.contact_cue) <= 12 or min(result.contact_cue)<0 or
                        len(set(result.contact_cue)) != len(result.contact_cue) or
                        len(result.scene_id or ())!=1 or result.all_scenes or result.scene_range):
                    self.error('Contact recovery requires one scene, 2 to 12 distinct --contact-cue indices and --contact-output.')
                if result.contact_output.exists() or not result.contact_output.parent.is_dir():
                    self.error('--contact-output must be a new file under an existing directory.')
                if result.profile_json and result.profile_json.resolve()==result.contact_output.resolve():
                    self.error('Choose separate profile and contact files.')
        if result.command == 'audit-detection':
            from .detection_masks import MaskOptions
            try:
                MaskOptions.from_args(result)
            except ValueError as error:
                self.error(str(error))
            if result.cue_index is not None and result.cue_index < 0:
                self.error('--cue-index must be nonnegative (0-based VTT cue index).')
            if result.sweep is not None and result.cue_index is None:
                self.error('--sweep requires --cue-index.')
        if result.command == 'report-merge':
            result.explicit_goal_policy = result.goal_policy is not None
            result.goal_policy = result.goal_policy or 'identity'
            if not result.solve and (result.feasibility_trials is not None or result.targeted_trials is not None):
                self.error('--feasibility-trials and --targeted-trials require --solve.')
            if result.feasibility_trials is None:
                result.feasibility_trials = 6
            if result.targeted_trials is None:
                result.targeted_trials = 8
            if result.solver_goal_first and not result.solve:
                self.error('--solver-goal-first requires --solve.')
            if result.profile_json and not result.solve:
                self.error('--profile-json requires --solve.')
            for field in ('solver_cpus', 'solver_trials'):
                value = getattr(result, field)
                if value is not None and not 1 <= value <= 16:
                    self.error('--' + field.replace('_', '-') + ' must be in 1..16.')
            if result.solver_memory_mb is not None and result.solver_memory_mb <= 0:
                self.error('--solver-memory-mb must be positive.')
            if not result.solve and (result.strict is not None or result.stop_on_stagnation is not None or result.solver_cpus is not None or result.solver_trials != 1
                    or result.solver_memory_mb is not None or result.solver_scheduling != 'batch'):
                self.error('Solver execution options require --solve.')
            if result.feasibility_trials < 0:
                self.error('--feasibility-trials must be nonnegative.')
            if result.targeted_trials < 0:
                self.error('--targeted-trials must be nonnegative.')
            outside = [getattr(result, name) for name in ('max_outside_coverage_loss',
                       'max_outside_split_pairs', 'max_outside_joined_pairs', 'max_new_outsider_observations')]
            if any(v is not None and v < 0 for v in outside):
                self.error('Outside impact limits must be nonnegative.')
            if any(v is not None for v in outside) and not result.solve:
                self.error('Outside impact limits require --solve.')
            if result.compare_scene_strategies and not result.solve:
                self.error('--compare-scene-strategies requires --solve')
            if result.physical_pair and result.goal_policy != 'identity-physical':
                self.error('--physical-pair requires --goal-policy identity-physical')
            if result.solver_validation and not result.solve:
                self.error('--solver-validation requires --solve')
            if result.yaml_output and not result.solve:
                self.error('--yaml-output requires --solve')
            if result.yaml_mode == 'diff' and (not result.solve or not (result.yaml_output or result.checkpoint)):
                self.error('--yaml-mode diff requires --solve and --yaml-output or --checkpoint')
            if result.solver_sampler!='heuristic' and not result.solve:
                self.error('--solver-sampler requires --solve')
            if result.compare_anchor_rules and not result.solve:
                self.error('--compare-anchor-rules requires --solve')
            if result.solver_report and not result.solve:
                self.error('--solver-report requires --solve')
            if (result.checkpoint or result.resume) and not result.solve:
                self.error('--checkpoint/--resume require --solve')
            if result.resume and not result.checkpoint:
                self.error('--resume requires --checkpoint')
            if not (result.performer_set or result.performer_id or result.identity_id or result.split_performer):
                self.error('report-merge requires --performer-set, --performer-id, --identity-id or --split-performer')
            for selector in ('performer_id', 'identity_id'):
                values = getattr(result, selector)
                if values is not None and len(values) < 2:
                    self.error(f'recognition report-merge requires at least two --{selector.replace("_", "-")} values')
        return result


def _arguments(command, *, retained=False):
    scope = command.add_mutually_exclusive_group()
    scope.add_argument('--scene-id', action='append', type=stash_id,
                       help='Only this scene; repeat for explicit multiple IDs.' if not retained else
                            'Limit identities and portrait evidence to this scene; repeat for multiple IDs.')
    scope.add_argument('--all-scenes', action='store_true',
                       help='Explicit one-time full-library selection.' if not retained else
                            'Use all retained scenes in the face database (the default); never scan scenes.')
    command.add_argument('--face-config', type=Path, help='Face-only YAML; default facial_recognition.yml.')
    command.add_argument('--faces-db', type=Path, help='Override the separate face SQLite; default faces_state.sqlite3.')
    command.add_argument('--device', choices=('cuda', 'cpu', 'auto'), help='Override models.device; default CUDA, CPU is explicit.')
    command.add_argument('--retry-unresolved-images', action='store_true',
                         help='Retry uncertain portrait writes for selected owned performers after fresh image/identity checks.')
    command.add_argument('--progress-style', choices=('auto', 'compact', 'verbose', 'off'), default='auto',
                         help='Performer/candidate progress and ETA; verbose includes quality details; off keeps errors and summary.' if retained else
                              'Scene/frame progress and ETA; verbose includes quality details and the names YAML starter; off keeps errors and summary.')


def performer_set(value):
    return [stash_id(part.strip()) for part in value.split(',')]


def split_performer(value):
    performer, separator, values = value.partition(':')
    examples = tuple(values.split(',')) if separator else ()
    if separator and (len(set(examples)) < 2 or len(set(examples)) != len(examples) or
                      any(not oid or ':' in oid or any(c.isspace() for c in oid) for oid in examples)):
        raise argparse.ArgumentTypeError('Expected ID or ID:OBS_A,OBS_B[,OBS_C...] for distinct people.')
    return stash_id(performer), examples


def performer_scene(value):
    parts = value.split(':')
    if len(parts) != 2:
        raise argparse.ArgumentTypeError('Expected PERFORMER_ID:SCENE_ID')
    return tuple(stash_id(part.strip()) for part in parts)


def performer_observation(value):
    parts = value.split(':')
    if len(parts) != 2 or not parts[1].strip() or any(c.isspace() for c in parts[1].strip()):
        raise argparse.ArgumentTypeError('Expected PERFORMER_ID:OBSERVATION_ID')
    return stash_id(parts[0].strip()), parts[1].strip()


def parser(*, parser_class=RecognitionParser):
    root = parser_class(prog='stash_ai.py recognition', allow_abbrev=False,
                                   description='On-demand facial recognition independent of tagging.')
    commands = root.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check-config', allow_abbrev=False,
        help='Explain interactions between effective recognition YAML thresholds (offline).')
    check.add_argument('--face-config', type=Path, help='Recognition YAML; defaults to facial_recognition.yml.')
    check.add_argument('--compare-config', type=Path, help='Estimate changes for another YAML against retained scan heads.')
    check.add_argument('--faces-db', type=Path, help='Read-only source for the change estimate.')
    check.add_argument('--scope', help='Limit the estimate to a single Stash scope.')
    check.add_argument('--all', dest='show_all', action='store_true', help='Include passing active checks.')
    check.add_argument('--json', action='store_true', help='Print a machine-readable report.')
    from .config_check import DEFAULT_SCORE_GAP
    check.add_argument('--min-score-gap', type=float, default=DEFAULT_SCORE_GAP,
        help='Adjacent-cue body score spacing (0..1, default %(default)s).')
    contact = commands.add_parser('contact-recover', allow_abbrev=False,
        help='Propose two local tracks in a short two-subject VTT clip or ordered local frames.')
    source = contact.add_mutually_exclusive_group(required=True)
    source.add_argument('--scene-id', type=stash_id, help='One original Stash VTT scene.')
    source.add_argument('--frame', type=Path, action='append', help='Repeat for 2 to 12 images from the same clip.')
    contact.add_argument('--cue-index', type=int, action='append', help='Repeat with --scene-id for 2 to 12 original VTT indices.')
    contact.add_argument('--face-config', type=Path)
    contact.add_argument('--device', choices=('cuda', 'cpu', 'auto'))
    contact.add_argument('--faces-db', type=Path, help='Override the SQLite path for --link-retained.')
    contact.add_argument('--link-retained', action='store_true', help='Compare tracks with a compatible completed VTT run, read-only.')
    contact.add_argument('--review-html', type=Path, help='Also create a private offline review with original images and switchable masks.')
    contact.add_argument('--single-model', action='store_true', help='Skip the second RF-DETR size.')
    contact.add_argument('--output', type=Path, required=True, help='New private JSON file with clip-local tracks and masks.')
    review = commands.add_parser('contact-review', allow_abbrev=False,
        help='Apply an offline review to its original contact tracks without running models.')
    review.add_argument('--scene-id', type=stash_id, help='Original Stash VTT scene for --link-retained.')
    review.add_argument('--face-config', type=Path)
    review.add_argument('--faces-db', type=Path)
    review.add_argument('--link-retained', action='store_true', help='Verify live VTT cues and compare stored masks read-only.')
    review.add_argument('--tracks', type=Path, required=True, help='Original private contact tracks JSON.')
    review.add_argument('--decisions', type=Path, required=True, help='Decisions saved by the matching offline page.')
    review.add_argument('--output', type=Path, required=True, help='New reviewed contact JSON.')
    capacity=commands.add_parser('estimate-capacity',allow_abbrev=False,
        help='Estimate retained evidence sizes from bounded read-only samples; emits JSON.')
    capacity.add_argument('--face-config',type=Path)
    capacity.add_argument('--faces-db',type=Path)
    for name,default in [('target-scenes',10000),('cues-per-scene',300),('sample-scenes',32)]:
        capacity.add_argument('--'+name,type=int,default=default)
    for name,default in [('positive-fraction',.7),('faces-per-cue',2.),('bodies-per-cue',2.),('sqlite-overhead',1.35)]:
        capacity.add_argument('--'+name,type=float,default=default)
    for kind in ('faces', 'bodies'):
        capacity.add_argument(f'--other-{kind}-per-cue', type=float,
            help=f'Mean {kind} per cue outside the positive fraction. Supply both rates for a full projection.')
    migration = commands.add_parser('migrate-config', allow_abbrev=False,
        help='Write a complete v2 recognition YAML from the effective input policy (offline).')
    migration.add_argument('--face-config', type=Path, required=True, help='Existing recognition YAML.')
    migration.add_argument('--output', type=Path, required=True, help='New v2 YAML file.')
    for name, aliases, help_text in (
            ('db-status', ['db-report'], 'Inspect recognition database health, table sizes and estimated VACUUM savings (offline).'),
            ('db-vacuum', ['db-compact'], 'Compact the idle recognition database without changing evidence or history (offline).'),
            ('db-prune', [], 'Preview obsolete recognition evidence retention; --apply removes eligible data (offline).')):
        maintenance = commands.add_parser(name, aliases=aliases, allow_abbrev=False, help=help_text)
        maintenance.add_argument('--face-config', type=Path, help='Recognition YAML selecting the database path.')
        maintenance.add_argument('--faces-db', type=Path, help='Existing recognition SQLite; overrides storage.database.')
        maintenance.add_argument('--json', action='store_true', help='Print machine-readable sizes and counts as JSON.')
        maintenance.add_argument('--progress-style', choices=('auto', 'compact', 'verbose', 'off'), default='auto')
        if name == 'db-status':
            maintenance.add_argument('--check-crops', choices=('off','references','full'), default='off',
                                     help='Check retained crop addresses and optionally hash their payloads.')
            maintenance.add_argument('--crop-check-limit', type=int, default=10000,
                                     help='Maximum unique crop addresses to inspect (0 checks all).')
        if name == 'db-vacuum':
            maintenance.add_argument('--dry-run', action='store_true', help='Report estimated savings without executing VACUUM.')
        if name == 'db-prune':
            mode = maintenance.add_mutually_exclusive_group()
            mode.add_argument('--apply', action='store_true', help='Apply the retention plan atomically; default is preview.')
            mode.add_argument('--dry-run', action='store_true', help='Explicit read-only preview (the default).')
            maintenance.add_argument('--scope', help='Limit to one Stash scope; default all scopes for the configured model.')
            maintenance.add_argument('--scene-id', action='append', type=stash_id, help='Limit to these scenes; repeatable.')
    repair = commands.add_parser('repair-face-crop', allow_abbrev=False,
        help='Repair one existing retained JPEG from its verified VTT, including historical scan revisions.')
    repair.add_argument('--observation-id', required=True, help='Exact retained face observation ID.')
    repair.add_argument('--face-config', type=Path, help='Recognition YAML for the source sampling and JPEG byte limit.')
    repair.add_argument('--faces-db', type=Path, help='Existing recognition database; overrides storage.database.')
    run = commands.add_parser('run', allow_abbrev=False, help='Recognize selected scenes and publish eligible people.')
    _arguments(run)
    run.add_argument('--contact-cue', action='append', type=int, help='After a successful run, recover two local tracks at these original VTT indices (repeat 2 to 12 times).')
    run.add_argument('--contact-output', type=Path, help='New contact JSON file for the selected cues of one scene.')
    profile_help = 'Write aggregate stage timings and measured resource usage to a new JSON file.'
    run.add_argument('--review-body-variants',action='store_true',
                     help='Include review trace and run extra SapiensID controls on valid full, masked and unshared crops.')
    run.add_argument('--review-trace', action='store_true',
                     help='Retain per-stage review evidence for Extended and private Replay exports.')
    run.add_argument('--profile-json', metavar='FILE', type=Path, help=profile_help)
    run.add_argument('--check-config', action='store_true',
        help='Print advisory threshold diagnostics to stderr before recognition.')
    run.add_argument('--scene-range', action='append', type=scene_range, metavar='START-END',
        help='Existing scenes in this inclusive ID range; repeat for multiple ranges and combine with --scene-id. Cannot be used with --all-scenes.')
    evaluation = commands.add_parser('evaluate', allow_abbrev=False,
        help='Evaluate labelled retained VTT embeddings offline in isolated RAM; never publish.')
    selection = evaluation.add_mutually_exclusive_group(required=True)
    selection.add_argument('--scene-id', action='append', type=stash_id)
    selection.add_argument('--all-scenes', action='store_true')
    evaluation.add_argument('--labels', type=Path, required=True,
        help='JSON object mapping retained observation IDs to explicit human truth labels.')
    evaluation.add_argument('--gallery-audit', action='store_true',
        help='Audit labelled frozen body reference banks with and without the true owner.')
    evaluation.add_argument('--stable-body-order', action='store_true',
        help='Experiment with evidence order for body-first seeds in isolated replay only.')
    evaluation.add_argument('--body-holdout', type=int, metavar='MAX_FALSE_PAIRS',
        help='Run an extra cold per-scene body threshold sweep with purged leave-one-scene-out validation.')
    evaluation.add_argument('--compare-config', action='append', type=Path,
        help='Additional YAML with the same model/detection contract; repeatable.')
    evaluation.add_argument('--batch-size', action='append', type=int,
        help='Scenes per replay; 0 means joint. Repeatable; default compares 0 and 1.')
    evaluation.add_argument('--scene-order', action='append', choices=('numeric', 'reverse', 'shuffle'),
        help='Import order; repeatable. Default numeric. Joint rebuild remains canonical.')
    evaluation.add_argument('--shuffle-seed', type=int, default=0)
    evaluation.add_argument('--history', action='append', choices=('cold', 'retained'),
        help='Retained copies external evidence to RAM, excluding all selected scenes. Default cold.')
    evaluation.add_argument('--repeat-runs', type=int, default=1,
        help='Repeat each trial on its own resulting state, reporting each pass.')
    evaluation.add_argument('--retune-from-baseline', action='store_true',
        help='Run baseline first inside each comparison trial, then apply its changed policy.')
    evaluation.add_argument('--face-config', type=Path)
    evaluation.add_argument('--faces-db', type=Path)
    evaluation.add_argument('--scope')
    evaluation.add_argument('--output', type=Path, help='New JSON output file; stdout if omitted.')
    tuning = commands.add_parser('tune', allow_abbrev=False,
        help='Search a bounded threshold grid using isolated retained-VTT replays; never publish.')
    selection = tuning.add_mutually_exclusive_group(required=True)
    selection.add_argument('--scene-id', action='append', type=stash_id)
    selection.add_argument('--all-scenes', action='store_true')
    tuning.add_argument('--grid', type=Path, required=True,
        help='JSON object mapping dotted threshold names to arrays of trial values.')
    tuning.add_argument('--labels', type=Path,
        help='Optional observation-to-truth JSON; without labels only partition comparisons are reported.')
    tuning.add_argument('--max-trials', type=int, default=64, help='Cartesian grid limit including baseline (1..1024).')
    tuning.add_argument('--split-unit', choices=('scene_component','truth_identity'), default='scene_component',
                        help='Keep scenes and linked people together, or opt into the legacy person split.')
    tuning.add_argument('--max-false-merge-pairs', type=int, default=0)
    tuning.add_argument('--face-config', type=Path)
    tuning.add_argument('--faces-db', type=Path)
    tuning.add_argument('--scope')
    tuning.add_argument('--output', type=Path)
    tuning.add_argument('--yaml-output', type=Path,
        help='New YAML patch file, written only for a proposal passing the independent truth holdout.')
    sync=commands.add_parser('sync-identities',allow_abbrev=False,
        help='Inspect queued recognition scene-link repairs; --apply publishes current retained assignments without inference.')
    sync.add_argument('--apply',action='store_true',help='Publish queued current assignments and acknowledge successful scenes.')
    sync.add_argument('--scene-id',action='append',type=stash_id,help='Only these queued scene IDs; omitted selects the current model queue.')
    sync.add_argument('--face-config',type=Path,
        help='Recognition YAML matching the active face scan policy and the retained identity decisions.')
    sync.add_argument('--faces-db',type=Path,help='Existing face SQLite database.')
    sync.add_argument('--progress-style',choices=('auto','compact','verbose','off'),default='auto')
    audit = commands.add_parser('audit-alignment', allow_abbrev=False,
        help='Read-only YuNet landmark and aligned 112px crop audit; local biometric images, explicit scenes only.')
    audit.add_argument('--scene-id', action='append', type=stash_id, required=True,
        help='Scene to inspect; repeat for at most 16 explicit IDs.')
    audit.add_argument('--output-dir', type=Path, required=True,
        help='Nonexistent private local directory for sensitive PNGs and manifest.json.')
    audit.add_argument('--max-samples-per-scene', type=int,
        help='Optional positive limit on saved passing faces per scene; omitted exports all passing faces.')
    audit.add_argument('--cue-index', action='append', type=int,
        help='0-based index in selected VTT cues to inspect; repeat to target specific frames.')
    audit.add_argument('--face-config', type=Path, help='Recognition YAML used for detector and quality gates.')
    audit.add_argument('--device', choices=('cuda','cpu','auto'),
        help='YuNet detector execution device; recognizer weights are not loaded.')
    detection = commands.add_parser('audit-detection', allow_abbrev=False,
        help='Export every VTT cue of one scene as PNG with face and pose detections for visual tuning.')
    detection.add_argument('--scene-id', type=stash_id, required=True)
    detection.add_argument('--output-dir', type=Path, required=True,
        help='New local directory for annotated full-cue PNGs and manifest.json.')
    detection.add_argument('--cue-index', type=int,
        help='Inspect only this 0-based original VTT cue index (from the exported PNG filename).')
    detection.add_argument('--sweep', type=Path,
        help='YAML/CSV parameter,value table; requires --cue-index. Stack baseline and independent trials into one PNG.')
    detection.add_argument('--mask-view', choices=('overlay', 'contour', 'panels', 'off'), default='overlay',
        help='SAM mask display: overlay (default), contour, overlay plus per-person raw/cleaned panels, or off. Does not enable SAM.')
    detection.add_argument('--mask-opacity', type=float, default=.25,
        help='Mask fill opacity in 0..1 (default: 0.25); contours and pose points remain opaque.')
    detection.add_argument('--hide-rejected-masks', action='store_true',
        help='Hide rejected masks and their prompt rings; keep rejection reasons in the legend/JSON.')
    detection.add_argument('--face-config', type=Path, help='Current detector YAML; default facial_recognition.yml.')
    detection.add_argument('--device', choices=('cuda', 'cpu', 'auto'), help='Override detector execution device.')
    detection.add_argument('--progress-style', choices=('auto', 'compact', 'verbose', 'off'), default='auto')
    desktop = commands.add_parser('tune-detection', allow_abbrev=False,
        help='Browse original VTT cues and run face/pose detection on demand in a desktop window.')
    desktop.add_argument('--scene-id', type=stash_id, help='Optional initial scene to preview.')
    desktop.add_argument('--face-config', type=Path, help='Recognition YAML; default facial_recognition.yml.')
    desktop.add_argument('--labelled-cues', type=Path, help='Run a labelled A/B comparison using this JSON list.')
    desktop.add_argument('--comparison-dir', type=Path, help='New private directory for A/B panels and scores.')
    desktop.add_argument('--compare-config', type=Path, help='Open Configuration B from a second YAML.')
    desktop.add_argument('--device', choices=('cuda', 'cpu', 'auto'), help='Override detector execution device.')
    portraits = commands.add_parser('portraits', allow_abbrev=False,
        help="Refresh existing identities' portraits without scanning or rebuilding identities.",
        description='Refresh portraits from retained identity memberships and current portrait settings. '
                    'Defaults to all eligible published identities; does not change identities, scene links or names.')
    portraits.add_argument('--performer-id', action='append', type=stash_id,
        help='Only this Stash performer ID; repeat for multiple people. Uses all their retained scenes unless --scene-id limits the evidence.')
    _arguments(portraits, retained=True)
    cleanup = commands.add_parser('cleanup', allow_abbrev=False,
        help='Preview or remove local orphans and verified cross-installation duplicates.',
        description='Default cleanup finds local orphans and exact duplicates from all other '
                    'recognition databases. Preview is the default. Deletion requires --apply.')
    selection = cleanup.add_mutually_exclusive_group()
    selection.add_argument('--orphans-only', action='store_true',
        help='Only clean up local orphans. Leave profiles from every other installation alone.')
    selection.add_argument('--duplicates-from', type=UUID, metavar='UUID',
        help='Only exact duplicates from this installation (first UUID in the Stash token). '
             'Keep the current database profile. Skip ordinary orphans and other installations.')
    selection.add_argument('--keep-current', action='store_true',
        help='After a reset, keep ALL profiles of the current database, including historical ones. '
             'Remove generated profiles from other installations even without a matching portrait or scenes.')
    cleanup.add_argument('--allow-empty-current', action='store_true',
        help='With --keep-current --apply, allow clearing old results before the new database '
             'has published any profiles to this Stash.')
    mode = cleanup.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true',
        help='Delete verified candidates in the selected mode. Default preview writes local history and reconciles prior deletions.')
    mode.add_argument('--no-history', action='store_true',
        help='Preview with read-only SQLite access, without recording a run or reconciling prior deletions.')
    cleanup.add_argument('--face-config', type=Path, help='Face-only YAML; default facial_recognition.yml.')
    cleanup.add_argument('--faces-db', type=Path, help='Existing face SQLite to compare with Stash; must exist.')
    cleanup.add_argument('--progress-style', choices=('auto', 'compact', 'verbose', 'off'), default='auto')
    identity = commands.add_parser('report-identity', allow_abbrev=False,
        help='Export every retained member face of one identity as PNG with recorded assignment evidence (offline, read-only).')
    selector = identity.add_mutually_exclusive_group(required=True)
    selector.add_argument('--identity-id', help='Internal face identity ID, as shown by recognition report.')
    selector.add_argument('--performer-id', type=stash_id, help='Stash performer ID linked to the identity.')
    identity.add_argument('--restore-crops', action='store_true', help='Read verified VTT for omitted or inconsistent face crops. The report keeps the database read-only.')
    identity.add_argument('--output-dir', type=Path, required=True,
        help='New local directory for all retained face PNGs and manifest.json.')
    identity.add_argument('--face-config', type=Path, help='Recognition YAML selecting the recognizer namespace.')
    identity.add_argument('--faces-db', type=Path, help='Existing face SQLite database.')
    identity.add_argument('--scope', help='Stash scope; required if the performer ID occurs in multiple scopes.')
    inspect = commands.add_parser('inspect-identity', allow_abbrev=False,
        help='Open the offline desktop inspector for recorded observation assignments.')
    selector = inspect.add_mutually_exclusive_group(required=True)
    selector.add_argument('--identity-id', help='Internal identity ID.')
    selector.add_argument('--performer-id', type=stash_id, help='Linked numeric Stash performer ID.')
    inspect.add_argument('--scope', help='Stash instance scope.')
    inspect.add_argument('--observation-id', help='Initially show this retained observation.')
    inspect.add_argument('--face-config', type=Path, help='Recognition YAML selecting the model namespace.')
    inspect.add_argument('--faces-db', type=Path, help='Existing recognition SQLite database.')
    performer = commands.add_parser('inspect-performer', allow_abbrev=False,
        help='Browse current performer observations across scenes in the desktop inspector.')
    selector = performer.add_mutually_exclusive_group(required=True)
    selector.add_argument('--performer-id', type=stash_id)
    selector.add_argument('--identity-id')
    performer.add_argument('--scope')
    performer.add_argument('--observation-id')
    performer.add_argument('--face-config', type=Path)
    performer.add_argument('--faces-db', type=Path)
    performer.add_argument('--offline', action='store_true', help='Use retained crops only.')
    scene_inspect = commands.add_parser('inspect-scene', allow_abbrev=False,
        help='Browse scene identities, all their retained observations and unassigned scene evidence in a desktop tree.')
    scene_inspect.add_argument('--scene-id', type=stash_id, required=True)
    scene_inspect.add_argument('--scope', help='Stash instance scope, required for ambiguous scene IDs.')
    unassigned = commands.add_parser('inspect-unassigned', aliases=['inspect-withheld'], allow_abbrev=False,
        help='Browse unassigned face and body observations across all scenes in a desktop window.')
    unassigned.set_defaults(command='inspect-unassigned')
    unassigned.add_argument('--scope', help='Stash instance scope, required for databases with multiple scopes in this namespace.')
    for inspector in (scene_inspect, unassigned):
        inspector.add_argument('--offline', action='store_true',
            help='Use stored crops only. By default, selected missing previews are reconstructed from verified Stash VTT.')
        inspector.add_argument('--face-config', type=Path, help='Recognition YAML selecting the model namespace.')
        inspector.add_argument('--faces-db', type=Path, help='Existing recognition SQLite database.')
    builder = commands.add_parser('solver-builder', allow_abbrev=False,
        help='Build and copy a solver command from retained performer portraits and sample goals.')
    builder.add_argument('--face-config', type=Path, help='Input recognition YAML.')
    builder.add_argument('--faces-db', type=Path, help='Existing recognition SQLite database.')
    builder.add_argument('--scope', help='Stash scope; required for a multi-scope catalogue.')
    review = commands.add_parser('report-fragmentation', allow_abbrev=False,
        help='Export labels, decisions and VTT diagrams without source images in an offline ZIP.')
    review.add_argument('--face-config', type=Path, help='Input recognition YAML used by Solver Builder.')
    review.add_argument('--faces-db', type=Path, help='Existing recognition SQLite database.')
    review.add_argument('--scope', help='Stash scope for a multi-scope catalogue.')
    source = review.add_mutually_exclusive_group(required=True)
    source.add_argument('--draft', type=Path, help='Solver Builder draft for this database, YAML and scope.')
    source.add_argument('--latest-run', action='store_true', help='Review the latest retained rebuild without labels.')
    from .extended_review import MODES
    review.add_argument('--export-mode', choices=MODES, type=str.lower, default='standard',
                        help='Standard keeps the existing ZIP. Replay includes private biometric vectors.')
    review.add_argument('--compare-with',type=Path,help='Previous Builder ZIP for an automatic comparison.json.')
    review.add_argument('--no-vtt', action='store_true', help='Omit the HTML diagrams. Extended and Replay still contain numeric geometry and matrices.')
    review.add_argument('--homogeneity', action='store_true', help='Include labelled splits, exclusions and independent group review hints.')
    review.add_argument('--truth-labels', type=Path, help='Optional observation-to-person JSON for pair metrics. Labels are not exported.')
    review.add_argument('--output', type=Path, required=True, help='New .zip file for offline analysis.')
    merge_report = commands.add_parser('report-merge', allow_abbrev=False,
        help='Compare two Stash performers or internal identities and propose verified YAML changes for frozen-catalogue consolidation (offline, read-only).')
    merge_report.add_argument('--split-performer', action='append', type=split_performer, default=[],
        metavar='ID[:OBS_A,OBS_B,...]', help='Dissolve a mixed performer into existing Stash performers. Any sample '
        'may be withheld. Assigned examples must belong to different performers. Repeatable, alone or with merge sets.')
    selector = merge_report.add_mutually_exclusive_group()
    selector.add_argument('--performer-id', action='append', type=stash_id,
        help='Stash performer ID linked to an identity; provide at least twice. Merged predecessor IDs are resolved automatically.')
    selector.add_argument('--performer-set', action='append', type=performer_set,
        help='Comma-separated Stash IDs to merge; repeat for mutually disjoint sets.')
    selector.add_argument('--identity-id', action='append',
        help='Internal face identity ID; provide at least twice. Merged predecessor IDs are resolved automatically.')
    merge_report.add_argument('--face-config', type=Path, help='Recognition YAML selecting the recognizer and current thresholds.')
    merge_report.add_argument('--faces-db', type=Path, help='Existing face SQLite database.')
    merge_report.add_argument('--scope', help='Restrict both identities to this Stash scope; required if a performer ID occurs in multiple scopes.')
    merge_report.add_argument('--output', type=Path, help='New JSON report path; stdout if omitted. Includes copyable YAML patches.')
    merge_report.add_argument('--progress-style', choices=('auto', 'compact', 'verbose', 'off'), default='auto',
        help='Live progress on a terminal, sparse events when redirected, or detailed verbose output.')
    merge_report.add_argument('--yaml-output', type=Path, help='Export the best tested configuration, including best-effort or unchanged results; requires --solve.')
    merge_report.add_argument('--yaml-mode', choices=('full', 'diff'), default='full',
        help='YAML export: full configuration (default) or only changed keys relative to the input baseline; diff must be merged into that baseline before use.')
    merge_report.add_argument('--solver-validation', type=Path, help='After choosing the winner, replay a labelled holdout manifest and up to three omitted cue series.')
    merge_report.add_argument('--solve', action='store_true', help='Search configurations using full replay of merge goals.')
    merge_report.add_argument('--solver-goal-first', action='store_true',
        help='Experimentally defer full search trials using a replay on merge and split goal scenes.')
    merge_report.add_argument('--compare-scene-strategies',action='store_true',
        help='Screen tracklet, endpoint and scene-support families on training goals; optionally validate on a labelled holdout.')
    merge_report.add_argument('--include-performer-observation', action='append', type=performer_observation,
        metavar='PERFORMER_ID:OBSERVATION_ID', help='Require this retained physical observation to join a goal performer. Repeatable.')
    merge_report.add_argument('--include-performer-track', action='append', type=performer_observation,
        metavar='PERFORMER_ID:BODY_ID', help='Freeze all observations of this retained anonymous body track as positive goals.')
    merge_report.add_argument('--physical-pair',action='append',default=[],metavar='FACE:BODY',
        help='Label two retained observations of one physical person in one cue for identity-physical training goals. Repeatable.')
    merge_report.add_argument('--goal-policy', choices=('identity','identity-physical','strict'), default=None,
        help='Goal evaluation: identity (default) tolerates bounded noisy membership losses; identity-physical also accepts a frozen linked body as the same physical vote; strict requires every original observation. Explicit selection uses goal evaluation, including for two IDs.')
    merge_report.add_argument('--complete-cast-scenes', action='extend', type=scene_intervals, default=[],
        metavar='ID[,ID|START-END...]', help='Freeze the current cast size for each named scene. Repeatable.')
    merge_report.add_argument('--exclude-performer-scene', action='append', type=performer_scene,
        metavar='PERFORMER_ID:SCENE_ID',
        help='Declare that a performer from a goal set must not appear in this scene; repeatable. '
             'Applies to the whole set after alias resolution, in both goal policies; never forces recognition assignments.')
    merge_report.add_argument('--exclude-performer-observation', action='append', type=performer_observation,
        metavar='PERFORMER_ID:OBSERVATION_ID',
        help='Exclude one retained observation (and its linked face/body addresses) from a goal-set person; '
             'use observation_id from report-identity manifest.json. Repeatable; never forces recognition assignments.')
    merge_report.add_argument('--max-trials', type=int, default=500, help='Maximum replay budget including baseline (default: 500; may stop when candidates are exhausted).')
    merge_report.add_argument('--stop-on-stagnation', action=argparse.BooleanOptionalAction, default=None,
        help='Stop after bounded plateau refinement instead of continuing exploration (YAML default: disabled).')
    merge_report.add_argument('--feasibility-trials', type=int, default=None,
        help='Initial permissive production probes within --max-trials (default: 6; 0 disables early probes). '
             'Reports observed reachability separately from goal acceptance.')
    merge_report.add_argument('--targeted-trials', type=int, default=None,
        help='Measured per-set merge trials before permissive probes, within --max-trials '
             '(default: 8; 0 disables the targeted lane).')
    for flag, meaning in (
            ('coverage-loss', 'lost assignments'), ('split-pairs', 'split observation pairs'),
            ('joined-pairs', 'newly joined observation pairs')):
        merge_report.add_argument('--max-outside-'+flag, type=int,
            help='Optional maximum '+meaning+' outside goal observations, relative to baseline replay.')
    merge_report.add_argument('--max-new-outsider-observations', type=int,
        help='Optional maximum additional non-goal observations attached to goal identities versus baseline.')
    merge_report.add_argument('--solver-cpus', type=int, help='Joint CPU budget, 1..16; enables bounded solver execution.')
    merge_report.add_argument('--strict', action=argparse.BooleanOptionalAction, default=None,
                              help='Enforce matching constraints on solver recommendations (YAML default: enabled). Use --no-strict for unconstrained search.')
    merge_report.add_argument('--solver-trials', type=int, default=1, help='Requested simultaneous trial capacity (default: 1); errors if CPU/RAM admission would reduce it.')
    merge_report.add_argument('--solver-memory-mb', type=mb_argument, metavar='MB',
        help='Total trial memory admission budget in MB (1 MB = 1048576 bytes; fractions allowed); not a hard RSS limit.')
    merge_report.add_argument('--solver-scheduling', choices=('batch', 'async'), default='batch', help='Deterministic batches or completion-driven search; both support checkpoint resume.')
    merge_report.add_argument('--profile-solver', '--profile-report', dest='profile_solver', action='store_true',
        help='Profile report execution and optional solver trials; final output cost is included in the stderr summary.')
    merge_report.add_argument('--profile-json', metavar='FILE', type=Path, help=profile_help + ' Requires --solve.')
    merge_report.add_argument('--solver-sampler', choices=('heuristic','tpe'), default='heuristic', help='Optional learned proposal lane alongside heuristics; TPE uses Optuna included in the CPU/GPU profiles.')
    merge_report.add_argument('--compare-anchor-rules', action='store_true',
        help='Reserve up to two trials to compare whole regional anchor rules with the best configured-rule trial.')
    merge_report.add_argument('--solver-report', choices=('compact', 'full'),
        help='Solver JSON detail for --output or stdout (default: compact). Use full for raw per-observation evidence.')
    merge_report.add_argument('--solver-seed', type=int, default=0, help='Reproducible optional sampler seed (default: 0).')
    merge_report.add_argument('--checkpoint', type=Path, help='Durable solver journal; writes best YAML alongside it if --yaml-output is omitted.')
    merge_report.add_argument('--resume', action='store_true', help='Resume --checkpoint with identical inputs, code and search settings; --max-trials may be increased.')
    merge_report.add_argument('--simulate', action='store_true',
        help='Replay baseline and proposals on all latest compatible scenes in this scope, in private RAM.')
    report = commands.add_parser('report', allow_abbrev=False,
        help='Explain suspected identity fragmentation in one retained scene (offline, read-only).')
    report.add_argument('--scene-id', required=True, type=stash_id)
    report.add_argument('--face-config', type=Path, help='Recognition YAML used for the selected run.')
    report.add_argument('--faces-db', type=Path, help='Existing face SQLite database.')
    report.add_argument('--compare-scene-id', action='append', type=stash_id,
        help='Compare all retained anchor samples with another scene, including withheld observations; repeatable.')
    report.add_argument('--scope', help='Stash scope, required only when the same scene ID occurs in multiple scopes.')
    report.add_argument('--output', type=Path, help='New JSON report path; stdout if omitted.')
    report.add_argument('--limit', type=int, default=20, help='Maximum suspect pairs to include (1..500).')
    report.add_argument('--min-mean', type=float,
                        help='Minimum cross-group cosine mean to include; default match_threshold - 0.20.')
    return root


def main(argv=None, *, services=None):
    args = parser().parse_args(argv)
    if args.command == 'contact-review' and not args.link_retained:
        from .contact_decisions import execute
        return execute(args)
    solver_profile = (args.command == 'solver-builder' or
                      args.command == 'report-fragmentation' and args.draft is not None or
                      args.command == 'report-merge' and args.solve)
    config = load(args.face_config, database=getattr(args, 'faces_db', None),
                  device=getattr(args, 'device', None), detection_preview=args.command == 'tune-detection',
                  solver_profile=solver_profile)
    if args.command == 'check-config':
        from .config_check import display, report
        result = report(config, args.min_score_gap)
        if args.compare_config:
            from .config_impact import estimate
            second = load(args.compare_config, database=config.database)
            result['impact'] = estimate(config, second, scope=args.scope)
        display(result, show_all=args.show_all, as_json=args.json)
        return 0
    if args.command == 'run' and args.check_config:
        import sys
        from .config_check import display, report
        display(report(config), stream=sys.stderr)
    if args.command == 'run' or args.command == 'report-merge' and args.solve:
        from .work_locations import invocation, validate_outputs
        if args.faces_db is not None:
            configured = load(args.face_config, device=getattr(args, 'device', None))
            validate_outputs(configured, (args.faces_db,))
        if args.command == 'report-merge':
            validate_outputs(config, (args.output, args.yaml_output, args.checkpoint))
        def dispatch():
            with invocation(config):
                return _execute(args, config, services)
        if args.profile_json is not None:
            from .command_profile import execute as profile_command
            return profile_command(args, config, dispatch)
        return dispatch()
    return _execute(args, config, services)


def _execute(args, config, services):
    if args.command == 'contact-review':
        from .contact_decisions import execute
        return execute(args, config, services)
    if args.command == 'contact-recover':
        from .contact_recovery import execute
        return execute(args, config, services)
    if args.command == 'estimate-capacity':
        from .capacity import execute
        return execute(args,config)
    if args.command == 'migrate-config':
        from .config_export import migrate
        return migrate(config, args.output)
    if args.command == 'repair-face-crop':
        from .demand_crops import repair_observation
        return repair_observation(config, args.observation_id, services)
    if args.command == 'db-prune':
        from .db_retention import execute
        return execute(args, config)
    if args.command in ('db-status', 'db-report', 'db-vacuum', 'db-compact'):
        from .db_maintenance import execute
        return execute(args, config)
    if args.command == 'evaluate':
        from .offline_evaluation import execute
        return execute(args, config)
    if args.command == 'tune':
        from .threshold_tuning import execute
        return execute(args, config)
    if args.command == 'audit-alignment':
        from .alignment_audit import execute as audit
        return audit(args, config, services=services)
    if args.command == 'audit-detection':
        from .detection_audit import execute
        return execute(args, config, services=services)
    if args.command == 'tune-detection':
        if args.labelled_cues or args.comparison_dir:
            from .detection_comparison import execute
            return execute(args, config, services=services)
        try:
            from .tune_window import execute
        except ImportError as error:
            if error.name not in ('tkinter', '_tkinter', 'PIL.ImageTk'):
                raise
            raise RuntimeError('Install Tkinter and Pillow ImageTk for this Python environment. '
                               'Check Tk with python -m tkinter.') from error
        return execute(args, config, services=services)
    if args.command == 'report-fragmentation':
        from .fragmentation_review import execute
        return execute(args, config)
    if args.command == 'report':
        from .fragmentation_report import execute
        return execute(args, config)
    if args.command in ('inspect-identity', 'inspect-scene', 'inspect-performer', 'inspect-unassigned', 'solver-builder'):
        try:
            if args.command == 'solver-builder':
                from .goal_builder_window import execute
            else:
                from .identity_window import execute
        except ImportError as error:
            if error.name not in ('tkinter', '_tkinter', 'PIL.ImageTk'):
                raise
            raise RuntimeError('The identity inspector requires Tkinter and Pillow ImageTk. '
                               'Check Tk with python -m tkinter.') from error
        return execute(args, config)
    if args.command == 'report-identity':
        from .identity_report import execute
        return execute(args, config)
    if args.command == 'report-merge':
        if (args.solve or args.performer_set or args.split_performer or args.complete_cast_scenes or args.exclude_performer_scene or args.exclude_performer_observation
                or getattr(args, 'explicit_goal_policy', False) or args.physical_pair
                or args.goal_policy != 'identity' or args.include_performer_observation or args.include_performer_track
                or len(args.performer_id or args.identity_id) > 2):
            from .merge_goals import execute
            return execute(args, config)
        from .merge_report import execute
        return execute(args, config)
    if args.command == 'cleanup':
        from .cleanup_orphans import execute
        return execute(args, config, services=services)
    if args.command == 'sync-identities':
        from .sync_publications import execute
        return execute(args,config,services=services)
    from .run import execute
    result = execute(args, config, services=services)
    if result == 0 and args.command == 'run' and getattr(args, 'contact_cue', None):
        from .contact_recovery import after_run
        return after_run(args, config, services)
    return result
