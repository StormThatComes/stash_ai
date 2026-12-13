"""Exact shortlist by mean upper bound, using bounded RAM or scratch pages."""
import numpy as np


class QueryIndex:
    def __init__(self,banks,budget):
        self.score_rows = 1
        self.banks=banks;self.means=self.disk=None;self.batch_rows=1;self.tile=64
        if not banks:return
        dimension=banks[0][3].shape[1];self.dimension=dimension
        sources=sum(f.nbytes+b.nbytes for _,_,b,f in banks)
        available=budget-sources*4
        mean_bytes=len(banks)*dimension*8
        if available>=mean_bytes+64*dimension*8:
            self.means=np.empty((len(banks),dimension),dtype='float64')
            for i,(_,_,_,f) in enumerate(banks):self.means[i]=f.mean(axis=0,dtype='float64')
            available-=mean_bytes+64*dimension*8
        else:
            # At least one centroid is needed to score a query. Never allocate the
            # full bank or a full nomination mask on the fallback path.
            self.tile=max(1,min(64,max(0,available)//max(1,dimension*16)))
            from .scratch_space import connect
            self.disk=connect()
            try:
                self.disk.execute('PRAGMA cache_size=-128')
                self.disk.execute('CREATE TABLE centroids(start INTEGER PRIMARY KEY, data BLOB)')
                for start in range(0,len(banks),self.tile):
                    block=np.empty((min(self.tile,len(banks)-start),dimension),dtype='float64')
                    for i in range(len(block)):block[i]=banks[start+i][3].mean(axis=0,dtype='float64')
                    self.disk.execute('INSERT INTO centroids VALUES (?,?)',(start,block.tobytes()))
                self.disk.commit()
            except BaseException:
                self.close();raise
            return
        self.batch_rows=max(1,min(16,available//(dimension*8+(len(banks)+7)//8+2048)))
        # Two scores per bank plus input, gather, mask and product workspace.
        # The 64-reference tile is already reserved above. Leave short
        # budgets on the original streamed path, including scratch indexes.
        row_bytes = len(banks)*16 + 2*dimension*8 + 4096
        self.score_rows = max(1, min(self.batch_rows, available // row_bytes))

    def scored(self, rows, floor, excluded=()):
        """Score every nominated face reference, retaining query and bank order."""
        from itertools import islice
        from .profiling import count
        rows = iter(rows)
        while group := list(islice(rows, self.score_rows)):
            if len(group) == 1:
                row, face = group[0]
                yield row, face, self._scalar(face, floor, excluded)
                continue
            queries = np.asarray([face for _, face in group], dtype='float64')
            results = np.full((len(group), len(self.banks), 2), np.nan, dtype='float64')
            for start, centroids in self.blocks():
                nominated = (queries @ centroids.T) + 1e-6 >= floor
                for offset in np.flatnonzero(nominated.any(axis=0)):
                    position = start + int(offset)
                    identity, _, _, faces = self.banks[position]
                    if identity.person in excluded:
                        continue
                    selected = np.flatnonzero(nominated[:, offset])
                    low, mean = _exact(queries[selected], faces)
                    results[selected, position, 0] = low
                    results[selected, position, 1] = mean
                    count('hybrid_query_exact_rows', len(selected))
                    count('hybrid_query_exact_blocks')
            for (row, face), values in zip(group, results):
                yield row, face, self._ordered(values)
            del results, values, queries

    def _scalar(self, face, floor, excluded):
        from .hybrid_evidence import scores
        query = np.asarray([face], dtype='float64')
        for bank in self.candidates(face, floor):
            if bank[0].person not in excluded:
                yield bank, scores(query, bank[3])

    def _ordered(self, values):
        for start in range(0, len(values), self.tile):
            block = values[start:start+self.tile]
            for offset in np.flatnonzero(~np.isnan(block[:, 0])):
                low, mean = block[offset]
                yield self.banks[start + int(offset)], dict(minimum=float(low), mean=float(mean))

    def close(self):
        if self.disk is not None:
            self.disk.close();self.disk=None
        self.means=None

    def blocks(self):
        if self.disk is not None:
            for start,data in self.disk.execute('SELECT start,data FROM centroids ORDER BY start'):
                yield start,np.frombuffer(data,dtype='float64').reshape(-1,self.dimension)
        elif self.means is not None:
            for start in range(0,len(self.banks),64):yield start,self.means[start:start+64]

    def candidates(self,face,floor):
        query=face.astype('float64',copy=False)
        for start,centroids in self.blocks():
            scores=centroids @ query
            for offset in np.flatnonzero(scores+1e-6>=floor):
                yield self.banks[start+int(offset)]

    def batch(self, rows, floor):
        from itertools import islice
        rows=iter(rows)
        while group:=list(islice(rows,self.batch_rows)):
            if len(group)==1:
                for row,face in group:yield row,face,self.candidates(face,floor)
                continue
            queries=np.asarray([face for _,face in group],dtype='float64')
            bits=np.empty((len(group),(len(self.banks)+7)//8),dtype='uint8')
            for start,centroids in self.blocks():
                mask=(queries@centroids.T)+1e-6>=floor
                packed=np.packbits(mask,axis=1,bitorder='little')
                bits[:,start//8:start//8+packed.shape[1]]=packed
            def selected(mask):
                for offset,byte in enumerate(mask):
                    for bit in range(8):
                        if int(byte)&(1<<bit):yield self.banks[offset*8+bit]
            for (row,face),mask in zip(group,bits):yield row,face,selected(mask)


def _exact(queries, faces):
    """Keep scalar 1 x D dot products and 64-column reductions for exact ties."""
    low = np.ones(len(queries), dtype='float64')
    total = np.zeros(len(queries), dtype='float64')
    for start in range(0, len(faces), 64):
        block = np.asarray(faces[start:start+64], dtype='float64')
        # A leading batch axis preserves the original one-row kernel. One
        # large GEMM can change last-bit scores at a decision boundary.
        products = (queries[:, None, :] @ block.T)[:, 0, :]
        np.minimum(low, products.min(axis=1), out=low)
        total += products.sum(axis=1, dtype='float64')
        del block, products
    return low, total / len(faces)
