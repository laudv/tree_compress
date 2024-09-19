import time
import numpy as np
import veritas
import itertools

from dataclasses import dataclass
from .util import count_nnz_leafs, metric, print_metrics, print_fit, isworse_relerr, Data
from scipy.sparse import csr_matrix, csc_matrix, bmat
from functools import partial
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.preprocessing import OneHotEncoder


@dataclass(init=False)
class CompressRecord:
    level: int
    tindex: float
    ttransform: float
    tsearch: float

    at: veritas.AddTree

    ntrees: int
    nnodes: int
    nleafs: int
    nnz_leafs: int

    mtrain: float
    mtest: float
    mvalid: float

    alphas: list
    clf_mtrain: list
    clf_mvalid: list

    def __init__(self, level, at):
        self.level = level
        self.tindex = 0.0
        self.ttransform = 0.0
        self.tsearch = 0.0

        self.at = at

        self.ntrees = len(at)
        self.nnodes = at.num_nodes()
        self.nleafs = at.num_leafs()
        self.nnz_leafs = count_nnz_leafs(at)

        self.mtrain = 0.0
        self.mtest = 0.0
        self.mvalid = 0.0

        self.alphas = []
        self.clf_mtrain = []
        self.clf_mvalid = []


@dataclass(init=False)
class AlphaRecord:
    lo: float
    hi: float
    alpha: float

    clf_mtrain: float
    clf_mvalid: float
    num_params: int
    num_removed: int
    num_kept: int
    frac_removed: float
    fit_time: float

    intercept: np.ndarray
    coefs: np.ndarray

    def __init__(self, lo, hi, alpha):
        self.lo = lo
        self.hi = hi
        self.alpha = alpha
        self.clf_mtrain = 0.0
        self.clf_mvalid = 0.0
        self.num_params = 0
        self.num_removed = 0
        self.num_kept = 0
        self.frac_removed = 0.0
        self.fit_time = 0.0
        self.intercept = None
        self.coefs = None


class AlphaSearch:
    def __init__(self, round_nsteps, mtrain_ref, mvalid_ref, isworse_fun):
        """Search for a regularizion strength parameter.
        """
        self.round_nsteps = round_nsteps
        self.mtrain_ref = mtrain_ref
        self.mvalid_ref = mvalid_ref
        self.isworse_fun = isworse_fun

        self.round = 0
        self.step = 1
        self.lo = -3
        self.hi = 4

        self.records = []

        self.set_lohis()

    def __iter__(self):
        return self

    def __next__(self):
        nsteps = self.nsteps()
        if self.step > nsteps:  # next round
            lo, hi = self.next_lohis()

            self.lo, self.hi = lo, hi
            self.set_lohis()
            self.step = 1

        lo, mid, hi = self.lohis[self.step - 1 : self.step + 2]
        alpha = np.power(10.0, mid)

        record = AlphaRecord(lo, hi, alpha)
        self.records.append(record)

        self.step += 1
        return record

    def isworse_tr(self, mtrain):
        return self.isworse_fun(mtrain, self.mtrain_ref)

    def isworse_va(self, mvalid):
        return self.isworse_fun(mvalid, self.mvalid_ref)

    def isnotworse_tr(self, mtrain):
        return not self.isworse_fun(mtrain, self.mtrain_ref)

    def isnotworse_va(self, mvalid):
        return not self.isworse_fun(mvalid, self.mvalid_ref)

    def overfits(self, mtrain, mvalid):
        cond1 = self.isnotworse_tr(mtrain)
        cond2 = self.isworse_va(mvalid)
        cond3 = self.isworse_fun(mvalid, mtrain)
        return cond1 and cond2 and cond3

    def underfits(self, mtrain, mvalid):
        cond1 = self.isworse_tr(mtrain)
        cond2 = self.isworse_va(mvalid)
        return cond1 and cond2

    def nsteps(self):
        return self.round_nsteps[self.round]

    def set_lohis(self):
        nsteps = self.nsteps()
        self.lohis = np.linspace(self.lo, self.hi, nsteps + 2)

    def quality_filter(self, records):
        filt = filter(
            lambda r: self.isnotworse_va(r.clf_mvalid)
            and r.frac_removed < 1.0
            and not self.isworse_fun(r.clf_mtrain, r.clf_mvalid),  # overfitting
            records,
        )
        return filt

    def next_lohis(self):
        nsteps = self.nsteps()
        num_rounds = len(self.round_nsteps)

        self.round += 1
        if self.round >= num_rounds:
            raise StopIteration()

        prev_round_records = self.records[-1 * nsteps :]

        # Out of the records whose validation metric is good enough...
        filt = self.quality_filter(prev_round_records)
        # ... pick the one with the highest alpha
        best = max(filt, default=None, key=lambda r: r.alpha)

        # If nothing was good enough, find the last record that was overfitting and the
        # first that was underfitting, and look at that transition in more detail
        r_over, r_under = None, None
        if best is None:
            for r in prev_round_records:
                if self.overfits(r.clf_mtrain, r.clf_mvalid):
                    r_over = r
                elif r_over is not None and self.underfits(r.clf_mtrain, r.clf_mvalid):
                    r_under = r
                    break
            if r_over is not None and r_under is not None:
                lo = (r_over.lo + r_over.hi) / 2.0
                hi = (r_under.lo + r_under.hi) / 2.0
                return lo, hi
            else:
                raise StopIteration()
        else:
            return best.lo, best.hi

    def get_best_record(self):
        # Out of the good enough solutions...
        filt = self.quality_filter(self.records)
        return max(filt, default=None, key=lambda r: r.frac_removed)


class Compress:
    def __init__(self, data, at, silent=False, seed=569):
        self.d = data
        self.silent = silent
        self.no_convergence_warning = silent
        self.seed = seed
        self.fit_intercept = True

        self.mtrain = metric(at, ytrue=self.d.ytrain, x=self.d.xtrain)
        self.mtest = metric(at, ytrue=self.d.ytest, x=self.d.xtest)
        self.mvalid = metric(at, ytrue=self.d.yvalid, x=self.d.xvalid)

        self.alpha_search_round_nsteps = [16, 8, 4]

        start_record = CompressRecord(-1, at)
        start_record.mtrain = self.mtrain
        start_record.mtest = self.mtest
        start_record.mvalid = self.mvalid
        self.records = [start_record]

        self.at = at
        self.nlv = at.num_leaf_values()
        if self.nlv > 1:  # multi-target or multiclass
            self.at_singletarget = [at.make_singleclass(k) for k in range(self.nlv)]
        else:  # single target or binary classification
            self.at_singletarget = [at]

        self.mtrain_fortarget = []
        self.mtest_fortarget = []
        self.mvalid_fortarget = []
        for target in range(self.nlv):
            at_target = self.at_singletarget[target]
            self.mtrain_fortarget.append(
                metric(at_target, ytrue=self.d.ytrain == target, x=self.d.xtrain)
            )
            self.mtest_fortarget.append(
                metric(at_target, ytrue=self.d.ytest == target, x=self.d.xtest)
            )
            self.mvalid_fortarget.append(
                metric(at_target, ytrue=self.d.yvalid == target, x=self.d.xvalid)
            )

        if not self.silent:
            print(
                "MODEL PERF:",
                f"mtr {self.mtrain:.3f} mte {self.mtest:.3f} mva {self.mvalid:.3f}",
            )

    def is_regression(self):
        return self.at.get_type() in {
            veritas.AddTreeType.REGR,
            veritas.AddTreeType.REGR_MEAN,
        }

    def _get_indexes(self, level, include_higher_leaves):
        return [
            self._get_index_fortarget(k, level, include_higher_leaves)
            for k in range(self.nlv)
        ]

    def _get_index_fortarget(self, target, level, include_higher_leaves):
        index = []  # tree_index -> node_idx -> col_idex
        num_cols = 0  # if 1, one intercept column of all ones

        for t in self.at_singletarget[target]:
            index0 = {}  # leaf_id -> node_id at level
            index1 = {}  # node_id at level -> xxmatrix column index

            # make an index: leaf_id -> [nodes along root-to-leaf path]
            for leaf_id in t.get_leaf_ids():
                n = leaf_id
                path = [n]
                while not t.is_root(n):
                    n = t.parent(n)
                    path.insert(0, n)

                # if this leaf is higher up than the level, either just take the leaf,
                if include_higher_leaves:
                    n_at_level = path[level] if len(path) > level else path[-1]

                # ... or do not include it this time.
                else:
                    n_at_level = path[level] if len(path) > level else None

                if n_at_level is not None:
                    index0[leaf_id] = n_at_level

                    if n_at_level not in index1:
                        index1[n_at_level] = num_cols
                        if t.is_root(n_at_level):
                            num_cols += 1
                        elif t.is_leaf(n_at_level):
                            num_cols += 1
                        else:
                            num_cols += 2

            index.append((index0, index1))
        return index, num_cols

    #def _transformx(self, x, indexes):
    #    blocks = []
    #    for k in range(self.nlv):
    #        index, num_cols = indexes[k]
    #        at = self.at_singletarget[k]
    #        xxk = self._transformx_fortarget(at, x, index, num_cols)
    #        blocks.append(xxk)
    #    nb = len(blocks)

    #    recipe = np.full((nb, nb), None, dtype=object)
    #    for k in range(nb):
    #        recipe[k, k] = blocks[k]

    #    xx = bmat(recipe, format=blocks[0].getformat())

    #    frac_nnz = xx.nnz / np.prod(xx.shape) if num_cols > 0 else 1.0
    #    if frac_nnz > 0.01:
    #        xx = xx.toarray()
    #    return xx

    def _transformx(self, at, x, index, num_cols):
        row_ind, col_ind = [], []
        values = []
        num_rows = x.shape[0]

        # AddTree transformation
        for m, t, (index0, index1) in zip(range(len(at)), at, index):
            for i, leaf_id in enumerate(t.eval_node(x)):
                if leaf_id not in index0:
                    continue

                leaf_value = t.get_leaf_value(leaf_id, 0)
                n_at_level = index0[leaf_id]
                if t.is_root(n_at_level) or t.is_leaf(n_at_level):
                    row_ind += [i]
                    col_idx = index1[n_at_level]
                    col_ind += [col_idx]
                    if t.is_root(n_at_level):
                        # a coefficient * leaf values for root nodes, no bias
                        values += [leaf_value]
                    else:
                        values += [1.0]  # only bias term for leaves
                else:
                    row_ind += [i, i]
                    col_idx = index1[n_at_level]
                    col_ind += [col_idx, col_idx + 1]
                    values += [1.0, leaf_value]

        if self.is_regression():  # Lasso
            xx = csc_matrix(
                (np.array(values), (row_ind, col_ind)), shape=(num_rows, num_cols)
            )
        else:
            xx = csr_matrix(
                (np.array(values), (row_ind, col_ind)), shape=(num_rows, num_cols)
            )
        return xx
    
    def _transformy(self, target, y):
        #if self.is_regression():
        #    if y.ndim == 2:
        #        return np.hstack([y[:, i] for i in range(self.nlv)])
        #    return y
        #else:
        #    ymat = self.y_encoder.transform(y.reshape(-1, 1)).toarray()
        #    ystacked = np.hstack([ymat[:, i] for i in range(self.nlv)])
        #    return ystacked
        if self.is_regression():
            if y.ndim == 2:
                return y[:, target]
            else:
                assert target == 0
                return y
        else:
            return (y == target).astype(int)

    def compress(self,
                 *,
                 relerr=None,
                 isworse_fun=None,
                 max_rounds=2):

        if relerr is not None:
            assert isworse_fun is None
            isworse_fun = partial(isworse_relerr, relerr=relerr)
        else:
            assert isworse_fun is not None

        last_record = self.records[-1]
        for i in range(max_rounds):
            if not self.silent:
                print(f"\n\nROUND {i+1}")

            self._compress_round(isworse_fun)

            new_record = self.records[-1]
            has_improved = last_record.nnodes <= new_record.nnodes
            last_record = new_record

            if has_improved:
                break
        return last_record.at

    def _compress_round(self, isworse_fun):
        for level in itertools.count():
            r = self.compress_level(level, isworse_fun)

            if not self.silent:
                r0 = self.records[0]
                r1 = self.records[-1]
                print_metrics("orig", r0)
                print_metrics("prev", r1, rcmp=r0, cmp=isworse_fun)
                print_metrics("now", r, rcmp=r0, cmp=isworse_fun)

                print("tr", self.mtrain_fortarget)
                print("te", self.mtest_fortarget)
                print("va", self.mvalid_fortarget)

                for target in range(self.nlv):
                    at_target = self.at_singletarget[target]
                    print(
                        target, ":",
                        np.array([
                        metric(at_target, ytrue=self.d.ytrain == target, x=self.d.xtrain) - self.mtrain_fortarget[target],
                        metric(at_target, ytrue=self.d.ytest == target, x=self.d.xtest) - self.mtest_fortarget[target],
                        metric(at_target, ytrue=self.d.yvalid == target, x=self.d.xvalid) - self.mvalid_fortarget[target]
                        ])
                    )
                    print

                print()

            self.records.append(r)

            max_depth = max(
                max(tree.depth(i) for i in tree.get_leaf_ids()) for tree in self.at
            )
            if level >= max_depth:
                if not self.silent:
                    print(f"DONE, depth of tree reached {level}, {max_depth}")
                break

        return self.records[-1].at

    def compress_level(self, level, isworse_fun):
        bests = []
        new_full_at = self._new_empty_addtree(self.nlv)

        tindex = 0.0
        ttransform = 0.0

        for target in range(self.nlv):
            t = time.time()
            index, num_cols = self._get_index_fortarget(target, level, True)
            tindex += time.time() - t
            at = self.at_singletarget[target]

            t = time.time()
            xxtrain = self._transformx(at, self.d.xtrain, index, num_cols)
            yytrain = self._transformy(target, self.d.ytrain)
            xxvalid = self._transformx(at, self.d.xvalid, index, num_cols)
            yyvalid = self._transformy(target, self.d.yvalid)
            ttransform += time.time() - t

            alpha_search = AlphaSearch(
                self.alpha_search_round_nsteps,
                self.mtrain_fortarget[target],
                self.mvalid_fortarget[target],
                isworse_fun,
            )
            clf = self._get_regularized_lin_clf(xxtrain)

            tsearch = time.time()
            for alpha_record in alpha_search:
                self._update_lin_clf_alpha(clf, alpha_record.alpha)
                clf = self.fit_coefficients(clf, xxtrain, yytrain, xxvalid, yyvalid, alpha_record)

                if not self.silent:
                    print_fit(alpha_record, alpha_search)

                atp = self.prune_trees(at, clf.intercept_, clf.coef_, index)

                #diff = atp.eval(self.d.xtrain)[:, 0]-clf.decision_function(xxtrain) 
                #assert diff < 1e-15

            tsearch = time.time() - tsearch

            best = alpha_search.get_best_record()

            if best is not None:
                intercept = best.intercept
                coefs = best.coefs
                atp = self.prune_trees(at, intercept, coefs, index)

                print(f"mtrain {best.clf_mtrain:.4f}")
                print(f"  atp  {metric(atp, ytrue=self.d.ytrain==target, x=self.d.xtrain):.4f}", atp)
                print(f"  at   {metric(at, ytrue=self.d.ytrain==target, x=self.d.xtrain):.4f}", at)
                print(f"mvalid {best.clf_mvalid:.4f}")
                print(f"  atp  {metric(atp, ytrue=self.d.yvalid==target, x=self.d.xvalid):.4f}")
                print(f"  at   {metric(at, ytrue=self.d.yvalid==target, x=self.d.xvalid):.4f}")

                self.at_singletarget[target] = atp
                bests.append(best)
            else:
                bests.append(None)
                atp = at
                print(
                    f"WARNING: weights of target {target} not updated,",
                    "combined model might fail",
                )

            new_full_at.add_trees(atp, target)

        self.at = new_full_at

        # record
        mtrain_prun = metric(self.at, ytrue=self.d.ytrain, x=self.d.xtrain)
        mtest_prun = metric(self.at, ytrue=self.d.ytest, x=self.d.xtest)
        mvalid_prun = metric(self.at, ytrue=self.d.yvalid, x=self.d.xvalid)
        record = CompressRecord(level, self.at)
        record.mtrain = mtrain_prun
        record.mtest = mtest_prun
        record.mvalid = mvalid_prun
        record.alphas = [b.alpha if b is not None else -1.0 for b in bests]
        record.clf_mtrain = [b.clf_mtrain if b is not None else np.nan for b in bests]
        record.clf_mvalid = [b.clf_mvalid if b is not None else np.nan for b in bests]
        record.tindex = tindex
        record.ttransform = ttransform
        record.tsearch = tsearch

        return record

    #def compress_level_fortarget(self, target, level, isworse_fun, index):

    #    ttransform = time.time()
    #    xxtrain = self._transformx_fortarget(target, self.d.xtrain, index)
    #    yytrain = self._transformy_fortarget(target, self.d.ytrain)
    #    xxvalid = self._transformx_fortarget(target, self.d.xvalid, index)
    #    yyvalid = self._transformy_fortarget(target, self.d.yvalid)
    #    ttransform = time.time() - ttransform

    #    if not self.silent:
    #        print(
    #            f"Level {level}, target {target}, xxtrain.shape {xxtrain.shape},",
    #            "dense," if isinstance(xxtrain, np.ndarray) else "sparse,",
    #            f"transform time: {ttransform:.2f}s"
    #        )
    #    alpha_search = AlphaSearch(self, isworse_fun)
    #    clf = self._get_regularized_lin_clf(xxtrain)

    #    tsearch = time.time()
    #    for alpha_record in alpha_search:
    #        self._update_lin_clf_alpha(clf, alpha_record.alpha)
    #        clf = self.fit_coefficients(clf, xxtrain, yytrain, xxvalid, yyvalid, alpha_record)

    #        if not self.silent:
    #            print_fit(alpha_record, alpha_search)

    #        #atp = self.prune_trees(clf.intercept_, clf.coef_, indexes)
    #        #print(atp)
    #        #print(clf.intercept_)
    #        #print(clf.coef_)

    #        #print(self._clf_decision_fun(clf, xxtrain))
    #        #print(atp.eval(self.d.xtrain))
    #        #print(self._clf_decision_fun(clf, xxtrain) - atp.eval(self.d.xtrain))
    #        
    #        #raise RuntimeError("check")

    #    tsearch = time.time() - tsearch

    #    return alpha_search.get_best_record()


    def fit_coefficients(self, clf, xxtrain, yytrain, xxvalid, yyvalid, alpha_record):
        import warnings
        from sklearn.exceptions import ConvergenceWarning

        fit_time = time.time()
        if self.no_convergence_warning:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                clf.fit(xxtrain, yytrain)
        else:
            clf.fit(xxtrain, yytrain)
        fit_time = time.time() - fit_time

        num_params = xxtrain.shape[1]
        num_removed = np.sum(np.abs(clf.coef_) < 1e-6)
        frac_removed = num_removed / num_params

        yhat_train = clf.predict(xxtrain)
        yhat_valid = clf.predict(xxvalid)

        alpha_record.clf_mtrain = metric(
            self.at, ytrue=yytrain, ypred=yhat_train
        )
        alpha_record.clf_mvalid = metric(
            self.at, ytrue=yyvalid, ypred=yhat_valid
        )
        alpha_record.num_params = num_params
        alpha_record.num_removed = num_removed
        alpha_record.num_kept = num_params - num_removed
        alpha_record.frac_removed = frac_removed
        alpha_record.intercept = np.copy(clf.intercept_)
        alpha_record.coefs = np.copy(clf.coef_)
        alpha_record.fit_time = fit_time

        return clf

    #def _clf_decision_fun(self, clf, xx):
    #    if self.is_regression():
    #        return clf.predict(xx).reshape(-1, 1)
    #    else:
    #        ypred = clf.decision_function(xx)
    #        num_ex = xx.shape[0] // self.nlv
    #        ytargets = []
    #        for k in range(self.nlv):
    #            ytarget = ypred[k * num_ex : (k + 1) * num_ex].reshape(-1, 1)
    #            ytargets.append(ytarget)
    #        return np.hstack(ytargets)

    #def _clf_predict(self, clf, xx):
    #    df = self._clf_decision_fun(clf, xx)
    #    if self.is_regression():
    #        return df
    #    elif self.nlv == 1: # binary classification
    #        return df > 0.0
    #    else:
    #        return df.argmax(axis=1)

    def _get_regularized_lin_clf(self, xxtrain):
        self.seed += 1

        if self.is_regression():
            precompute = isinstance(xxtrain, np.ndarray)  # dense only
            return Lasso(
                fit_intercept=self.fit_intercept,
                alpha=1.0,
                random_state=self.seed,
                max_iter=5_000,
                tol=1e-4,
                warm_start=True,
                precompute=precompute,
            )
        else:
            return LogisticRegression(
                fit_intercept=self.fit_intercept,
                penalty="l1",
                C=1.0,
                solver="liblinear",
                max_iter=5_000,
                tol=1e-4,
                n_jobs=1,
                random_state=self.seed,
                warm_start=True,
            )

    def _update_lin_clf_alpha(self, clf, alpha):
        if alpha <= 0.0:
            raise RuntimeError("alpha == 0.0?")

        if self.is_regression():
            assert isinstance(clf, Lasso)
            clf.alpha = 0.0001 * alpha
        else:
            assert clf.penalty == "l1"
            clf.C = 1.0 / alpha

    def _new_empty_addtree(self, num_leaf_values):
        if self.is_regression():
            at_type = veritas.AddTreeType.REGR
        else:
            at_type = veritas.AddTreeType.CLF_SOFTMAX
        return veritas.AddTree(num_leaf_values, at_type)

    def prune_trees(self, at, intercept, coefs, index):
        if self.is_regression():
            base_score = intercept if self.fit_intercept else 0.0
            coefs = coefs[:]
        else:
            base_score = intercept[0] if self.fit_intercept else 0.0
            coefs = coefs[0, :]

        atp = self._new_empty_addtree(1)
        atpp = atp.copy()
        offset = 0

        for m, t, (index0, index1) in zip(range(len(at)), at, index):
            # special case: if coef of full tree is 0.0, then drop the tree
            if t.root() in index1:
                offset = index1[t.root()]
                coef = coefs[offset]
                if coef == 0.0:
                    continue
            self._copy_tree(t, atp.add_tree(), coefs, index1)

            tp = atp[len(atp) - 1]
            pruner = _TreeZeroLeafPruner(tp)
            if not pruner.is_root_zero():
                tpp = atpp.add_tree()
                pruner.prune(tp.root(), tpp, tpp.root())

        atp.set_base_score(0, base_score)
        atpp.set_base_score(0, base_score)
        return atpp


    #def prune_trees(self, intercept, coefs, indexes):
    #    if self.is_regression():
    #        coefs = coefs[:]
    #        at_type = veritas.AddTreeType.REGR
    #    else:
    #        coefs = coefs[0, :]
    #        at_type = veritas.AddTreeType.CLF_SOFTMAX

    #    if self.nlv == 1:
    #        index, num_cols = indexes[0]
    #        return self.prune_trees_fortarget(self.at, at_type, intercept, coefs, index)
    #    else:
    #        atp_full = veritas.AddTree(self.nlv, at_type)
    #        num_cols_offset = 0

    #        # Extract the pruned trees per target, and combine it in the single
    #        # multiclass/multitarget AddTree ensemble
    #        for k in range(self.nlv):
    #            index, num_cols = indexes[k]
    #            coefs_pertarget = coefs[num_cols_offset:num_cols_offset+num_cols]
    #            num_cols_offset += num_cols
    #            atp_pertarget = self.prune_trees_fortarget(
    #                self.at_singletarget[k], at_type, coefs_pertarget, index
    #            )

    #            atp_full.add_trees(atp_pertarget, k)
    #            atp_full.set_base_score(k, atp_pertarget.get_base_score(0))

    #        return atp_full

    #def prune_trees_fortarget(self, at, at_type, intercept, coefs, index):
    #    print(intercept)
    #    print(coefs)
    #    base_score = intercept[0]

    #    atp = veritas.AddTree(1, at_type)
    #    atpp = atp.copy()
    #    offset = 0

    #    for m, t, (index0, index1) in zip(range(len(at)), at, index):
    #        # special case: if coef of full tree is 0.0, then drop the tree
    #        if t.root() in index1:
    #            offset = index1[t.root()]
    #            coef = coefs[offset]
    #            if coef == 0.0:
    #                continue
    #        self._copy_tree(t, atp.add_tree(), coefs, index1)

    #        tp = atp[len(atp) - 1]
    #        pruner = _TreeZeroLeafPruner(tp)
    #        if not pruner.is_root_zero():
    #            tpp = atpp.add_tree()
    #            pruner.prune(tp.root(), tpp, tpp.root())

    #    atp.set_base_score(0, base_score)
    #    atpp.set_base_score(0, base_score)
    #    return atpp

    def _copy_tree(self, t, tc, coefs, index1):
        self._copy_subtree(t, t.root(), tc, tc.root(), coefs, index1)

    def _copy_subtree(self, t, n, tc, nc, coefs, index1):
        stack = [(n, nc, 1.0, 0.0)]
        while len(stack) > 0:
            n, nc, coef, bias = stack.pop()

            if n in index1:
                assert coef == 1.0
                assert bias == 0.0

                offset = index1[n]
                if t.is_root(n):
                    bias, coef = 0.0, coefs[offset]
                elif t.is_leaf(n):
                    bias, coef = coefs[offset], 0.0
                else:
                    bias, coef = coefs[offset : offset + 2]

                if coef == 0.0:  # skip the branch, just predict bias
                    # print(f"cutting off branch {n}, leaf value {bias:.3f}")
                    tc.set_leaf_value(nc, 0, bias)
                    continue

            if t.is_internal(n):
                s = t.get_split(n)
                tc.split(nc, s.feat_id, s.split_value)
                stack.append((t.right(n), tc.right(nc), coef, bias))
                stack.append((t.left(n), tc.left(nc), coef, bias))
            else:
                leaf_value = bias + coef * t.get_leaf_value(n, 0)
                tc.set_leaf_value(nc, 0, leaf_value)


class _TreeZeroLeafPruner:
    def __init__(self, t):
        self.t = t
        self.is_zero = np.zeros(t.num_nodes(), dtype=bool)
        self._can_prune(t.root())

    # Mark which subtrees all have leaf values equal, and can be pruned
    def _can_prune(self, n):
        t = self.t
        if t.is_leaf(n):
            is_zero = t.get_leaf_value(n, 0) == 0.0
        else:
            is_zero_right = self._can_prune(t.right(n))
            is_zero_left = self._can_prune(t.left(n))
            is_zero = is_zero_left and is_zero_right
        self.is_zero[n] = is_zero
        return is_zero

    def is_root_zero(self):
        return self.is_zero[self.t.root()]

    # Copy the tree, skipping the prunable nodes
    def prune(self, n, tc, nc):
        t = self.t
        if t.is_internal(n):
            left, right = t.left(n), t.right(n)
            if not (self.is_zero[left] and self.is_zero[right]):
                s = t.get_split(n)
                tc.split(nc, s.feat_id, s.split_value)
                self.prune(right, tc, tc.right(nc))
                self.prune(left, tc, tc.left(nc))
            else:
                tc.set_leaf_value(nc, 0, 0.0)
        else:
            lv = t.get_leaf_value(n, 0)
            tc.set_leaf_value(nc, 0, lv)