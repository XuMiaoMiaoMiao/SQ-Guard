import numpy as np
import torch
from typing import Dict
import trimesh

from superflex.geometry import (
    PRIMITIVE_SUPERELLIPSOID,
    PRIMITIVE_SUPERPARABOLOID,
    superparaboloid_mesh,
)
from superflex.primitive_mesh import (
    dual_superparaboloid_mesh_numpy,
    primitive_mesh_numpy,
)
from superflex.utils.visualizations import generate_ncolors

def extend_dict(outdict):
    if isinstance(outdict['scale'], torch.Tensor): cls = torch
    else: cls = np
    
    B, N, _ = outdict['scale'].shape
    if 'tapering' not in outdict:
        outdict['tapering'] = cls.zeros((B, N, 2))
    if 'primitive_type' not in outdict:
        outdict['primitive_type'] = cls.zeros((B, N), dtype=cls.uint8)
    if 'bending' not in outdict or outdict['bending'].shape[-1] != 6: 
        if 'bending_k' in outdict and 'bending_a' in outdict:
            outdict['bending'] = cls.stack([
                outdict['bending_k'][..., 0], outdict['bending_a'][..., 0],
                outdict['bending_k'][..., 1], outdict['bending_a'][..., 1],
                outdict['bending_k'][..., 2], outdict['bending_a'][..., 2]
            ], -1)
        else:
            outdict['bending'] = cls.zeros((B, N, 6))
    return outdict

class PointCloud:
    def __init__(self, points, colors):
        self.points = points
        self.colors = colors

class PredictionHandler:
    def __init__(self, predictions: Dict[str, np.ndarray]):
        # BS: batch size
        # N : number of points
        # P : number of primitives
        self.names = predictions['names']
        self.pc = predictions['pc']                        # [BS, N, 3]
        self.assign_matrix = predictions['assign_matrix']  # [BS, N, P]
        self.scale = predictions['scale']                  # [BS, P, 3]
        self.rotation = predictions['rotation']            # [BS, P, 3, 3]
        self.translation = predictions['translation']      # [BS, P, 3]
        self.exponents = predictions['exponents']          # [BS, P, 2]
        # Heads emit existence as [B, P, 1], while saved legacy predictions
        # may already use [B, P].  Keep one canonical representation here so
        # all exporters index and broadcast the primitive axis consistently.
        self.exist = np.asarray(predictions['exist'])
        if self.exist.shape == (*self.scale.shape[:2], 1):
            self.exist = self.exist.squeeze(-1)
        if self.exist.shape != self.scale.shape[:2]:
            raise ValueError("exist must have shape [B, P] or [B, P, 1]")
        self.primitive_type = np.asarray(
            predictions.get(
                'primitive_type',
                np.zeros(self.scale.shape[:2], dtype=np.uint8),
            ),
            dtype=np.uint8,
        )
        if self.primitive_type.shape != self.scale.shape[:2]:
            raise ValueError("primitive_type must have shape [B, P]")
        if not np.all(np.isin(self.primitive_type, (0, 1))):
            raise ValueError("primitive_type contains an unknown primitive family")
        self.colors = generate_ncolors(self.translation.shape[1])  # Generate colors for each primitive

        # SuperFlex extension (bending and tapering)
        self.tapering = predictions['tapering']            # [BS, P, 2] (kx, ky)
        self.bending = predictions['bending']              # [BS, P, 6] (kbz, alphaz, kbx, alphax, kby, alphay)
        self.negative_scale = predictions.get('negative_scale')
        self.negative_exponents = predictions.get('negative_shape')
        self.negative_tapering = predictions.get('negative_tapering')
        self.negative_translation = predictions.get('negative_trans')
        self.sp_family_probability = predictions.get(
            'sp_family_probability'
        )
        self.family_choice_probability = predictions.get(
            'family_choice_probability'
        )
        self.last_choice_probability = predictions.get(
            'last_choice_probability'
        )
        self.family_se_exponents = predictions.get('family_se_shape')
        self.family_se_tapering = predictions.get('family_se_tapering')
        self.family_se_bending = predictions.get('family_se_bending')
        self.family_candidate_count = 0
        negative = (
            self.negative_scale,
            self.negative_exponents,
            self.negative_tapering,
            self.negative_translation,
        )
        if any(value is not None for value in negative):
            if not all(value is not None for value in negative):
                raise ValueError("Dual-SP predictions require every negative parameter")
            for attribute in (
                'negative_scale',
                'negative_exponents',
                'negative_tapering',
                'negative_translation',
            ):
                setattr(self, attribute, np.asarray(getattr(self, attribute)))
            if self.negative_scale.ndim < 2:
                raise ValueError(
                    "Dual-SP parameters must have shape [B, K, ...]"
                )
            self.family_candidate_count = int(self.negative_scale.shape[1])
            if not 1 <= self.family_candidate_count <= self.scale.shape[1]:
                raise ValueError("Dual-SP candidate count must lie in [1, P]")
            for value in negative:
                if np.asarray(value).shape[:2] != (
                    self.scale.shape[0],
                    self.family_candidate_count,
                ):
                    raise ValueError(
                        "Dual-SP parameters must share shape [B, K, ...]"
                    )
            first_candidate = self.scale.shape[1] - self.family_candidate_count
            if np.any(
                self.primitive_type[:, :first_candidate]
                == PRIMITIVE_SUPERPARABOLOID
            ):
                raise ValueError("Dual-SP candidates must be trailing tokens")
        family = (
            self.sp_family_probability,
            self.family_se_exponents,
            self.family_se_tapering,
            self.family_se_bending,
        )
        if any(value is not None for value in family):
            if not all(value is not None for value in family):
                raise ValueError(
                    "Selectable-family export requires every SE candidate parameter"
                )
            self.sp_family_probability = np.asarray(
                self.sp_family_probability
            )
            self.family_se_exponents = np.asarray(self.family_se_exponents)
            self.family_se_tapering = np.asarray(self.family_se_tapering)
            self.family_se_bending = np.asarray(self.family_se_bending)
            if self.sp_family_probability.ndim != 2:
                raise ValueError(
                    "sp_family_probability must have shape [B, K]"
                )
            candidate_count = int(self.sp_family_probability.shape[1])
            if self.sp_family_probability.shape != (
                self.scale.shape[0], candidate_count
            ):
                raise ValueError(
                    "sp_family_probability must have shape [B, K]"
                )
            if self.family_candidate_count not in (0, candidate_count):
                raise ValueError(
                    "family and Dual-SP candidate counts must match"
                )
            self.family_candidate_count = candidate_count
            for value in (
                self.family_se_exponents,
                self.family_se_tapering,
                self.family_se_bending,
            ):
                if value.shape[:2] != (
                    self.scale.shape[0], candidate_count
                ):
                    raise ValueError(
                        "candidate SE parameters must share shape [B, K, ...]"
                    )
        if self.family_choice_probability is not None:
            self.family_choice_probability = np.asarray(
                self.family_choice_probability
            )
            if self.family_choice_probability.shape != (
                self.scale.shape[0], self.family_candidate_count, 2
            ):
                raise ValueError(
                    "family_choice_probability must have shape [B, K, 2]"
                )
        if self.last_choice_probability is not None:
            self.last_choice_probability = np.asarray(
                self.last_choice_probability
            )
            if self.last_choice_probability.shape != (
                self.scale.shape[0], 1, 3
            ):
                raise ValueError(
                    "last_choice_probability must have shape [B, 1, 3]"
                )
    def save_npz(self, filepath):
        """Save accumulated outputs to compressed npz file."""
        values = dict(
            names=np.array(self.names),
            pc=np.stack(self.pc),
            assign_matrix=np.stack(self.assign_matrix),
            scale=np.stack(self.scale),
            rotation=np.stack(self.rotation),
            translation=np.stack(self.translation),
            exponents=np.stack(self.exponents),
            exist=np.stack(self.exist),
            tapering=np.stack(self.tapering),
            bending=np.stack(self.bending),
            primitive_type=np.stack(self.primitive_type).astype(np.uint8),
        )
        if self.negative_scale is not None:
            values.update(
                negative_scale=np.stack(self.negative_scale),
                negative_shape=np.stack(self.negative_exponents),
                negative_tapering=np.stack(self.negative_tapering),
                negative_trans=np.stack(self.negative_translation),
            )
        if self.sp_family_probability is not None:
            values.update(
                sp_family_probability=np.stack(self.sp_family_probability),
                family_se_shape=np.stack(self.family_se_exponents),
                family_se_tapering=np.stack(self.family_se_tapering),
                family_se_bending=np.stack(self.family_se_bending),
            )
        if self.family_choice_probability is not None:
            values["family_choice_probability"] = np.stack(
                self.family_choice_probability
            )
        if self.last_choice_probability is not None:
            values["last_choice_probability"] = np.stack(
                self.last_choice_probability
            )
        np.savez_compressed(filepath, **values)
    
    @classmethod
    def from_npz(cls, path: str):
        data = np.load(path, allow_pickle=True)
        data_dict = {key: data[key] for key in data.files}
        return cls(extend_dict(data_dict))

    @classmethod # TODO test!!
    def from_outdict(cls, outdict, pcs, names):
        extend_dict(outdict)
        predictions = {
            'names': names, 
            'pc': pcs.cpu().numpy(), 
            'assign_matrix': outdict['assign_matrix'].cpu().numpy(), 
            'scale': outdict['scale'].cpu().numpy(), 
            'rotation': outdict['rotate'].cpu().numpy(),
            'translation': outdict['trans'].cpu().numpy(), 
            'exponents': outdict['shape'].cpu().numpy(), 
            'exist': outdict['exist'].cpu().numpy(),
            'tapering': outdict['tapering'].cpu().numpy(),
            'bending': outdict['bending'].cpu().numpy(),
            'primitive_type': outdict['primitive_type'].cpu().numpy(),
        }
        for source, target in (
            ('negative_scale', 'negative_scale'),
            ('negative_shape', 'negative_shape'),
            ('negative_tapering', 'negative_tapering'),
            ('negative_trans', 'negative_trans'),
        ):
            if source in outdict:
                predictions[target] = outdict[source].cpu().numpy()
        if 'sp_family_probability' in outdict:
            predictions.update(
                sp_family_probability=outdict[
                    'sp_family_probability'
                ].squeeze(-1).cpu().numpy(),
                family_se_shape=outdict['family_se_shape'].cpu().numpy(),
                family_se_tapering=outdict[
                    'family_se_tapering'
                ].cpu().numpy(),
                family_se_bending=torch.stack(
                    (
                        outdict['family_se_bending_k'][..., 0],
                        outdict['family_se_bending_a'][..., 0],
                        outdict['family_se_bending_k'][..., 1],
                        outdict['family_se_bending_a'][..., 1],
                        outdict['family_se_bending_k'][..., 2],
                        outdict['family_se_bending_a'][..., 2],
                    ),
                    dim=-1,
                ).cpu().numpy(),
            )
        if 'last_choice_probability' in outdict:
            predictions['last_choice_probability'] = outdict[
                'last_choice_probability'
            ].cpu().numpy()
        if 'family_choice_probability' in outdict:
            predictions['family_choice_probability'] = outdict[
                'family_choice_probability'
            ].cpu().numpy()
        return cls(predictions)

    def append_outdict(self, outdict, pcs, names):
        extend_dict(outdict)
        self.names = np.concatenate((self.names, names), axis=0)
        self.pc = np.concatenate((self.pc, pcs.cpu().numpy()), axis=0)
        self.assign_matrix = np.concatenate((self.assign_matrix, outdict['assign_matrix'].cpu().numpy()), axis=0)
        self.scale = np.concatenate((self.scale, outdict['scale'].cpu().numpy()), axis=0)
        self.rotation = np.concatenate((self.rotation, outdict['rotate'].cpu().numpy()), axis=0)
        self.translation = np.concatenate((self.translation, outdict['trans'].cpu().numpy()), axis=0)
        self.exponents = np.concatenate((self.exponents, outdict['shape'].cpu().numpy()), axis=0)
        incoming_exist = outdict['exist'].cpu().numpy()
        if incoming_exist.shape == (*incoming_exist.shape[:2], 1):
            incoming_exist = incoming_exist.squeeze(-1)
        if incoming_exist.shape[1:] != self.exist.shape[1:]:
            raise ValueError("Appended existence has an incompatible shape")
        self.exist = np.concatenate((self.exist, incoming_exist), axis=0)
        self.tapering = np.concatenate((self.tapering, outdict['tapering'].cpu().numpy()), axis=0)
        self.bending = np.concatenate((self.bending, outdict['bending'].cpu().numpy()), axis=0)
        self.primitive_type = np.concatenate(
            (self.primitive_type, outdict['primitive_type'].cpu().numpy()),
            axis=0,
        )
        for attribute, key in (
            ('negative_scale', 'negative_scale'),
            ('negative_exponents', 'negative_shape'),
            ('negative_tapering', 'negative_tapering'),
            ('negative_translation', 'negative_trans'),
        ):
            current = getattr(self, attribute)
            incoming = outdict.get(key)
            if (current is None) != (incoming is None):
                raise ValueError("Cannot mix ordinary-SP and Dual-SP predictions")
            if current is not None:
                setattr(
                    self,
                    attribute,
                    np.concatenate((current, incoming.cpu().numpy()), axis=0),
                )
        incoming_family = outdict.get('sp_family_probability')
        if (self.sp_family_probability is None) != (incoming_family is None):
            raise ValueError("Cannot mix fixed-family and selectable-family predictions")
        if incoming_family is not None:
            incoming_bending = torch.stack(
                (
                    outdict['family_se_bending_k'][..., 0],
                    outdict['family_se_bending_a'][..., 0],
                    outdict['family_se_bending_k'][..., 1],
                    outdict['family_se_bending_a'][..., 1],
                    outdict['family_se_bending_k'][..., 2],
                    outdict['family_se_bending_a'][..., 2],
                ),
                dim=-1,
            )
            for attribute, incoming in (
                ('sp_family_probability', incoming_family.squeeze(-1)),
                ('family_se_exponents', outdict['family_se_shape']),
                ('family_se_tapering', outdict['family_se_tapering']),
                ('family_se_bending', incoming_bending),
            ):
                current = getattr(self, attribute)
                setattr(
                    self,
                    attribute,
                    np.concatenate((current, incoming.cpu().numpy()), axis=0),
                )
        incoming_choice = outdict.get('last_choice_probability')
        if (self.last_choice_probability is None) != (incoming_choice is None):
            raise ValueError(
                "Cannot mix fixed-family and ternary-choice predictions"
            )
        if incoming_choice is not None:
            self.last_choice_probability = np.concatenate(
                (
                    self.last_choice_probability,
                    incoming_choice.cpu().numpy(),
                ),
                axis=0,
            )
        incoming_binary_choice = outdict.get('family_choice_probability')
        if (self.family_choice_probability is None) != (
            incoming_binary_choice is None
        ):
            raise ValueError(
                "Cannot mix predictions with and without binary family choice"
            )
        if incoming_binary_choice is not None:
            self.family_choice_probability = np.concatenate(
                (
                    self.family_choice_probability,
                    incoming_binary_choice.cpu().numpy(),
                ),
                axis=0,
            )
    def get_segmented_pc(self, index):
        if isinstance(self.assign_matrix, torch.Tensor):
            assign_matrix = assign_matrix.cpu().numpy()[index]
        else:
            assign_matrix = self.assign_matrix[index]
        P = assign_matrix.shape[1]
        segmentation = np.argmax(assign_matrix, axis=1)
        colors = generate_ncolors(P)
        colored_pc = colors[segmentation]

        points = self.pc[index]
        colors = colored_pc / 255.0
        pc_obj = PointCloud(points=points, colors=colors)
        return pc_obj
    
    def get_segmented_pcs(self):
        pcs = []
        B = self.scale.shape[0]
        for b in range(B):
            pc = self.get_segmented_pc(b)
            pcs.append(pc)
        return pcs

    def get_meshes(self, resolution: int = 100, colors=True):
        meshes = []
        B = self.scale.shape[0]
        for b in range(B):
            try:
                mesh = self.get_mesh(b, resolution, colors)
                meshes.append(mesh)
            except Exception as e:
                print(f"Error generating mesh for index {b}: {e}")
                meshes.append(None)
        return meshes

    def get_mesh(self, index, resolution: int = 100, colors=True):
        P = self.scale.shape[1]
        first_candidate = P - self.family_candidate_count

        vertices = []
        faces = []
        if colors:
            v_colors = []
            f_colors = []
        os_vertices = 0
        for p in range(P):
            if self.exist[index, p] > 0.5:
                if self.primitive_type[index, p] == PRIMITIVE_SUPERPARABOLOID:
                    if self.negative_scale is None:
                        mesh = superparaboloid_mesh(
                            self.scale[index, p],
                            self.exponents[index, p],
                            self.tapering[index, p],
                            self.rotation[index, p],
                            self.translation[index, p],
                            height_segments=max(3, resolution),
                            radial_segments=max(3, resolution),
                        )
                    else:
                        if p < first_candidate:
                            raise ValueError(
                                "Dual-SP primitive is outside the trailing "
                                "candidate block"
                            )
                        candidate = p - first_candidate
                        mesh = dual_superparaboloid_mesh_numpy(
                            self.scale[index, p],
                            self.exponents[index, p],
                            self.tapering[index, p],
                            self.rotation[index, p],
                            self.translation[index, p],
                            self.negative_scale[index, candidate],
                            self.negative_exponents[index, candidate],
                            self.negative_tapering[index, candidate],
                            self.negative_translation[index, candidate],
                            n_meridian=max(3, resolution),
                            n_angular=max(3, resolution),
                        )
                else:
                    exponents = self.exponents[index, p]
                    tapering = self.tapering[index, p]
                    bending = self.bending[index, p]
                    if (
                        self.sp_family_probability is not None
                        and p >= first_candidate
                    ):
                        candidate = p - first_candidate
                        exponents = self.family_se_exponents[index, candidate]
                        tapering = self.family_se_tapering[index, candidate]
                        bending = self.family_se_bending[index, candidate]
                    mesh = self._superquadric_mesh(
                        self.scale[index, p], exponents,
                        self.rotation[index, p], self.translation[index, p],
                        tapering, bending, resolution
                    )
            
                vertices_cur, faces_cur = mesh

                vertices.append(vertices_cur)
                faces.append(faces_cur + os_vertices)

                if colors:
                    cur_color = self.colors[p]
                    v_colors.append(np.ones((vertices_cur.shape[0],3)) * cur_color)
                    f_colors.append(np.ones((faces_cur.shape[0],3)) * cur_color)

                os_vertices += len(vertices_cur)
        if not vertices:
            return trimesh.Trimesh(
                vertices=np.empty((0, 3), dtype=np.float32),
                faces=np.empty((0, 3), dtype=np.int64),
                process=False,
            )
        vertices = np.concatenate(vertices)
        faces = np.concatenate(faces)
        if colors:
            v_colors = np.concatenate(v_colors)/255.0
            f_colors = np.concatenate(f_colors)/255.0
            mesh = trimesh.Trimesh(vertices, faces, face_colors=f_colors, vertex_colors=v_colors)
        else:
            mesh = trimesh.Trimesh(vertices, faces)
                
        return mesh

    def _superquadric_mesh(self, scale, exponents, rotation, translation, tapering, bending, N):
        """Superellipsoid mesh, from the same builder the loss measures against.

        The previous hand-rolled version duplicated both poles into full rings
        and then "closed" them with two triangles that ran from one pole to the
        other straight through the interior of the object: a sphere of radius
        0.3 had faces at distance exactly 0 from its own centre.  Every mesh
        Chamfer computed against such an export was biased downwards, and worse
        for models with more primitives, since each one contributed its own
        pair of interior faces.
        """

        return primitive_mesh_numpy(
            scale,
            exponents,
            tapering,
            bending,
            rotation,
            translation,
            family=PRIMITIVE_SUPERELLIPSOID,
            n_meridian=max(2, int(N)),
            n_angular=max(3, int(N)),
        )
