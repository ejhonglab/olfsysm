#include "olfsysm.hpp"

#include <math.h>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <iostream>
#include <functional>
#include <sstream>

#include <unordered_set>
#include <iomanip>
#include <set>
#include <map>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <exception>
#include <atomic>
#include <mutex>

/* So code can be compiled single threaded, to support debugging.
 * Only other OMP references should be in the preprocessor directives, which I think can
 * just be ignored (though that will generate compilation warning, which is good).
 * https://stackoverflow.com/questions/7847900 */
#ifdef _OPENMP
   #include <omp.h>
#else
   #define omp_get_thread_num() 0
#endif

// TODO delete? implementation of direct-array-saving that would use this is not
// currently finished below
/* Include cnpy.h only if we we have that .h file available (and referenced properly in
 * compilation). Optional library added as a git submodule, for writing dynamics
 * directly to .npy files for reading in Python. See README. */
// TODO set this in .hpp, so i can also conditionally use in binding code
// (or replace my own define w/  using has_include everywhere)
#if defined __has_include
# if __has_include ("cnpy.h")
#  define HAVE_CNPY
#  include "cnpy.h"
# endif
#endif

/* Concatenate all the given arguments, which can be of any type, into one
 * string. No separator is placed between the arguments! */
template<class... Args>
std::string cat(Args&&... args) {
    std::stringstream ss;
    (ss << ... << std::forward<Args>(args));
    return ss.str();
}

Logger::Logger(): _tee(false), tee_color(0) {}
Logger::Logger(Logger const&) {
    throw std::runtime_error("Can't copy Logger instances.");
}
void Logger::operator()(std::string const& msg) const {
    std::lock_guard<std::mutex> lock(mtx);
    // TODO change _tee=true by default?
    // TODO is std::cout "mutable" like fout is in header? need one reference to it
    // in class?
    if (_tee) {
        if (tee_color) {
            // TODO use cat instead of second << if need a string
            std::cout << "\x1b[" << tee_color << "m";
        }
        std::cout << msg;
        if (tee_color) {
            std::cout << "\x1b[0m";
        }
        std::cout << std::endl;
    }
    if (!fout) return;
    fout << msg << std::endl;
}
void Logger::operator()() const {
    this->operator()("");
}
void Logger::redirect(std::string const& path) {
    std::lock_guard<std::mutex> lock(mtx);
    fout.close();
    fout.open(path, std::ofstream::out | std::ofstream::app);
}
void Logger::tee() {
    std::lock_guard<std::mutex> lock(mtx);
    _tee = true;
}
void Logger::tee_off() {
    std::lock_guard<std::mutex> lock(mtx);
    _tee = false;
}
void Logger::disable() {
    std::lock_guard<std::mutex> lock(mtx);
    fout.close();
}

/* For random number generation. */
// NOTE: g_randdev only used in definition of g_randgen
// TODO would this not need a mutex across threads? is one in use somewhere?
// diff seed for each thread too?
// https://stackoverflow.com/questions/21237905
thread_local std::random_device g_randdev;
thread_local std::mt19937 g_randgen{g_randdev()};

// TODO move this assertion-replacement stuff into it's own header file -> include in
// all build system stuff
/* To replace usage of builtin C++ assert, which has two problems:
 * 1. it triggers an abort(), which does not seem like it can be easily handled by
 *    pytest (for tests in `al_analysis/test/test_mb_model.py`), potentially screwing up
 *    pytest state and subsequent test executation with abrupt exit.
 *
 *    https://p403n1x87.github.io/running-c-unit-tests-with-pytest.html#in-the-wild
 *    may have some more complicated alternative approaches to continuing testing after
 *    an abort, by using subprocesses. couldn't find a pre-existing extension with this
 *    purpose, but pytest-xdist may be helpful for running tests in subprocesses?
 *
 * 2. it requires special undefing NDEBUG defined by current build system, which is
 *    necessary to suppress some spurious assert failures that would often otherwise get
 *    tripped within the Eigen code
 */
// TODO log as custom exception type (in pybind11 bindings file) to indicate it's an
// error from within c++ code (or maybe convert to AssertionError?)?
// see: https://pybind11.readthedocs.io/en/stable/advanced/exceptions.html
// TODO also include the print_stack_trace(2) call source does after part i copied?
// (would need to pull in more code, and may want to do it a diff way...)
// TODO add (sep version?) w/ optional message
//
// NOTE: inside OpenMP parallel regions, the throwing code must be wrapped with
// `OmpExceptionCapture::run` (see below), or the exception terminates the process.
//
// NOTE: could potentially use __FUNCTION__ instead of __func__, if later is ever
// unavailable (may be the case on some compilers?). see:
// https://stackoverflow.com/questions/4384765
//
// Adapted from indiv's answer in https://stackoverflow.com/questions/37473
#define check(expr) do {                                                               \
    if (!(expr)) {                                                                     \
        throw std::invalid_argument(cat(                                               \
            __FILE__, ":", __LINE__, " in `", __func__, "` check `", #expr, "` failed" \
        ));                                                                            \
    }                                                                                  \
} while(0)

/* Captures the first exception thrown by work inside an OpenMP parallel region, so it
 * can be rethrown after the region (and so reach Python). An exception escaping a
 * parallel region calls std::terminate, which aborts the whole process without a
 * message.
 *
 * Wrap the body of each `omp for` iteration and each `omp single` block in `run`. Once
 * something has failed, later bodies are skipped, but every thread still reaches every
 * barrier and worksharing construct in the same order, so the region ends normally.
 * Loops whose condition is set inside a wrapped block must also stop on `failed()`.
 * Call `rethrow` right after the region. */
class OmpExceptionCapture {
public:
    template <typename F>
    void run(F&& body) {
        if (failed()) {
            return;
        }
        try {
            body();
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!exception_) {
                exception_ = std::current_exception();
            }
            failed_.store(true, std::memory_order_release);
        }
    }

    bool failed() const {
        return failed_.load(std::memory_order_acquire);
    }

    void rethrow() const {
        if (exception_) {
            std::rethrow_exception(exception_);
        }
    }

private:
    std::exception_ptr exception_;
    std::mutex mutex_;
    std::atomic<bool> failed_{false};
};

ModelParams const DEFAULT_PARAMS = []() {
    ModelParams p;

    // TODO TODO TODO delete all pre_start stuff? why is it (seemingly?) not being used
    // anymore? not used in main loop in sim_KC_layer at least...
    p.time.pre_start  = -2.0;
    p.time.start      = -0.5;
    p.time.end        = 0.75;
    p.time.stim.start = 0.0;
    p.time.stim.end   = 0.5;
    p.time.dt         = 0.5e-3;

    p.orn.taum             = 0.01;
    // TODO why is this only used in LN layer?
    // TODO TODO replace w/ actual size of orn_deltas on one dim (esp now that i'm using
    // connectome weights typically)? (should just be 51 vs 54?)
    p.orn.n_physical_gloms = 51;

    p.ln.taum   = 0.01;
    p.ln.tauGA  = 0.1;
    p.ln.tauGB  = 0.4;
    p.ln.thr    = 1.0;
    p.ln.inhsc  = 500.0;
    p.ln.inhadd = 200.0;

    p.pn.taum       = 0.01;
    p.pn.offset     = 2.9410;
    p.pn.tanhsc     = 5.3395;
    p.pn.inhsc      = 368.6631;
    p.pn.inhadd     = 31.4088;
    p.pn.noise.mean = 0.0;
    p.pn.noise.sd   = 0.0;

    // If this remains 0, will default to get_ngloms below.
    p.pn.n_total_boutons = 0;

    /* bouton related model param initialization*/
    p.pn.preset_wAPLPN   = false;
    p.pn.preset_wPNAPL   = false;
    p.pn.wAPLPN_pretune_scale = 1.0;
    p.pn.wPNAPL_pretune_scale = 1.0;
    p.pn.bouton_ves_p    = 0.0;
    p.pn.bouton_tau_r    = 0.2;
    p.pn.bouton_inh_divisive = false;

    p.kc.N                     = 2000;
    p.kc.nclaws                = 6;
    p.kc.uniform_pns           = false;
    p.kc.pn_drop_prop          = 0.0;
    p.kc.preset_wPNKC          = false;
    p.kc.seed                  = 0;
    p.kc.tune_apl_weights      = true;
    p.kc.preset_wAPLKC         = false;
    p.kc.preset_wKCAPL         = false;
    p.kc.normalize_apl_weights = true;
    p.kc.apl_weights_kc_mean   = false;
    p.kc.wAPLKC_pretune_scale  = 1.0;
    p.kc.wKCAPL_pretune_scale  = 1.0;

    // TODO is Vm resetting also typically done in integrate-and-fire models (should be,
    // right?), or was that a hack to add something like a refractory period here?
    // change anything about how the resetting is done?

    // TODO rename to indicate this is controlling whether spiking is required to drive
    // APL (and where APL input comes from)
    p.kc.pn_claw_to_apl           = false;

    // If false, claws will copy bouton (/PN) activity, and then inhibition will be
    // subtracted from there. If true, claw activity will start at, and return to 0,
    // with its own time constant, and it will integrate the input from the boutons.
    p.kc.claw_dynamics            = false;
    // TODO TODO maybe this should be faster than KCs? maybe about twice as fast?
    // (that's what i'm setting it to for now)
    // TODO TODO TODO try diff tau? longer? in conjunction w/ PN<>APL stuff actually
    // doing more? confirm this is having effect i expect?
    p.kc.claw_tau                 = 0.05;

    p.kc.n_apl_units              = 1;

    p.kc.use_kc_kc_inh            = false;
    p.kc.kc_kc_tau                = 0.05;
    p.kc.allow_negative_kc_kc     = false;
    p.kc.use_mbc1                 = false;
    p.kc.mbc1_tau                 = 0.05;
    p.kc.mbc1_thr                 = 0.0;
    p.kc.claw_sat                 = 0.0;
    p.kc.claw_sat_hard            = false;
    p.kc.claw_thr                 = 0.0;
    p.kc.claw_thr_width           = 0.0;
    p.kc.claw_thr_subgain         = 0.0;
    p.kc.claw_pow                 = 1.0;
    p.kc.claw_pow_ref             = 50.0;
    p.kc.ext_inh_scale            = 1.0;
    p.kc.apl_inh_divisive         = false;
    p.kc.claw_inh_pool            = 0.0;
    // no refractory period and no adaptation: after a spike Vm is reset to 0 and
    // integration resumes at the next step
    p.kc.refractory_period        = 0.0;
    p.kc.adapt_inc                = 0.0;
    p.kc.adapt_tau                = 0.2;
    // no threshold accommodation
    p.kc.accom_k                  = 0.0;
    p.kc.accom_tau                = 0.15;
    // the APL's inhibition linear in its potential (no curve at either site)
    p.kc.apl_curve_claws          = false;
    p.kc.apl_curve_boutons        = false;
    p.kc.apl_curve_ref            = 0.0;
    p.kc.apl_curve_n              = 1.0;
    p.kc.apl_curve_ceiling        = std::numeric_limits<double>::infinity();
    p.kc.apl_curve_thr            = 0.0;

    p.kc.ignore_ffapl             = false;
    p.kc.fixed_thr                = 0;
    p.kc.n_claws_active_to_spike  = -1;
    // TODO TODO ever make sense to have this false? delete? set default true at least?
    // maybe when using threshold per-claw it might make more sense (idk...)?
    // (only seem to set it False in mb_model.py when using homeostatic thresholds, and
    // i could move that logic in here)
    p.kc.add_fixed_thr_to_spont= false;
    p.kc.use_fixed_thr         = false;
    p.kc.use_vector_thr        = false;
    p.kc.use_homeostatic_thrs  = false;
    p.kc.thr_type              = "";
    p.kc.sp_target             = 0.1;
    p.kc.sp_factor_pre_apl     = 2.0;
    p.kc.thr_sp_acc            = 0.025;
    p.kc.sp_acc                = 0.1;
    p.kc.thr_sp_lr_coeff       = 50.0;
    // TODO change default to ~1.5 now? in current one-row-per-claw cases at least?
    p.kc.sp_lr_coeff           = 10.0;
    p.kc.linear_lr_falloff     = false;
    p.kc.binary_search_on_overshoot = false;
    p.kc.n_spikes_for_response = 1;

    // Will probably remain necessary to set this true, to exactly replicate Matt's
    // outputs, and paper outputs. Matt just did this to simplify and hasten convergence
    // in the particular case he was working with, but could also have been done by
    // hardecoding an initial weight scale stepsize, rather than pretending we start
    // with a particular response rate across KCs...
    //
    // For all other cases, we should try to keep this false.
    p.kc.hardcode_initial_sp   = false;

    // TODO make this higher? 50? could end up taking a long time just b/c of some code
    // error then though...
    p.kc.max_iters             = 100;
    p.kc.apltune_subsample     = 1;

    // TODO doc how each of these are diff (w/ units if i can). not currently mentioned
    // in .hpp file
    p.kc.taum                  = 0.01;
    // TODO TODO experiment w/ faster tau_inh? what do dynamics / responses look
    // like then?
    // from ann's matlab code about the meaning of each of these time constants:
    // "tau_inh: assume APL inhibition is slow (following the lead of LN
    // inhibition)"
    // "tau_Is: synaptic time constant, KC->inh"
    //
    // TODO TODO rename tau_apl2kc (back to what matt had it originally? what was
    // thiat? i something more meaningful?), now that it might also be shared for
    // PN<>APL calculation? or do i want a separate tau there? prob not?
    // would that probably effectively need a separate APL? (or separate
    // quantity tracked per bouton instead of 1 scalar globally? that even
    // make sense, or any reason for complexity [vs 1 APL scalar multiplied
    // by weights]?
    // TODO TODO TODO is tau_apl2kc even accurate here? this is more a time constant
    // for KC synaptic release onto APL, right? (and just for spiking KC responses,
    // probably?)
    p.kc.apl_taum              = 0.05;
    p.kc.tau_apl2kc            = 0.01;
    // the step at which a KC spike's drive to APL is as before (see olfsysm.hpp)
    p.kc.apl_spike_ref_dt      = 0.5e-3;

    // TODO what's tau_r? for vesicle release?
    p.kc.tau_r                 = 1.0;
    // olfsysm.hpp says that setting this to 0 should disable synaptic depression
    // (tau_r above is another parameter for synaptic depression)
    // TODO TODO what would be a good value for this if not disabled? grep matt's code
    // for this, and see if he has any non-zero values?
    p.kc.ves_p                 = 0.0;

    p.kc.save_vm_sims          = false;
    p.kc.save_spike_recordings = false;
    p.kc.save_nves_sims        = false;
    p.kc.save_inh_sims         = false;
    p.kc.save_Is_sims          = false;
    p.kc.save_claw_sims        = false;
    p.kc.save_apl_unit_sims    = false;

    p.ffapl.taum         = p.kc.apl_taum;
    p.ffapl.w            = 1.0;             // appropriate for LTS
    p.ffapl.coef         = "lts";
    p.ffapl.zero         = true;
    p.ffapl.nneg         = true;
    p.ffapl.gini.a       = 1.0;
    p.ffapl.gini.source  = "(-s)/s";
    p.ffapl.lts.m        = 1.5;

    // TODO delete? replace w/ scalar #-KCs (or #-claws, actually?) set in python?
    // already have N / #-claws for that?
    p.kc.kc_ids.clear();

    // TODO rename to remove wPNKC_ prefix?
    p.kc.wPNKC_one_row_per_claw = false;
    p.kc.allow_net_inh_per_claw = false;

    return p;
}();

/* (utility) Split a string by commas, and fill vec with the segments.
 * vec must be sized correctly! */
void split_regular_csv(std::string const& str, std::vector<std::string>& vec);

/* The exponential ('e') part of the smoothts MATLAB function included in the
 * Kennedy source.
 * Instead of returning the smoothed matrix, it smooths it in-place. */
void smoothts_exp(Matrix& vin, double wsize);

/* Fill out with numbers generated by rng. */
void add_randomly(std::function<double()> rng, Matrix& out);

/* Calculate the Gini-type FFAPL coefficient. */
double ffapl_coef_gini(ModelParams const& p,
        Column const& pn, Column const& pn_spont);

/* Calculate the lifetime sparseness FFAPL coefficient. */
double ffapl_coef_lts(ModelParams const& p,
        Column const& pn, Column const& pn_spont);

/* Build PNKC connectivity matrix w in place, with glom choice weighted by cxnd
 * and drop_prop (see ModelParams). */
void build_wPNKC_from_cxnd(
        Matrix& w, unsigned nc, Row const& cxnd, double drop_prop);

/* Build wPNKC as specified by the ModelParams. */
void build_wPNKC(ModelParams const& p, RunVars& rv);

/* Sample spontaneous PN output from odor 0 (but sampling before odor onset, so doesn't
 * matter which). */
Column sample_PN_spont(ModelParams const& p, RunVars const& rv);

/* Decide a KC threshold column from KC membrane voltage data. */
Column choose_KC_thresh(
        ModelParams const& p, Matrix& KCpks, Column const& spont_in);

/* Remove all columns <step in timecourse.*/
void remove_before(unsigned step, Matrix& timecourse);
/* Remove all pretime columns in all timecourses in r. */
void remove_all_pretime(ModelParams const& p, RunVars& r);

/* Get the list of odors that should be simulated (non-tuning). */
std::vector<unsigned> get_simlist(ModelParams const& p);

/*******************************************************************************
********************************************************************************
*********************                                      *********************
*********************            IMPLEMENTATIONS           *********************
*********************                                      *********************
********************************************************************************
*******************************************************************************/
inline unsigned get_ngloms(ModelParams const& mp) {
    return mp.orn.data.delta.rows();
}
inline unsigned get_nodors(ModelParams const& mp) {
    return mp.orn.data.delta.cols();
}

ModelParams::Time::Time() : stim(*this) {
}
ModelParams::Time::Time(Time const& o) : stim(*this) {
    pre_start  = o.pre_start;
    start      = o.start;
    end        = o.end;
    stim.start = o.stim.start;
    stim.end   = o.stim.end;
    dt         = o.dt;
}
ModelParams::Time::Stim::Stim(ModelParams::Time& o) : _owner(o) {
}
unsigned ModelParams::Time::Stim::start_step() const {
    return (start - _owner.pre_start)/_owner.dt;
}
unsigned ModelParams::Time::Stim::end_step() const {
    return (end - _owner.pre_start)/_owner.dt;
}
Row ModelParams::Time::Stim::row_all() const {
    Row ret(1, _owner.steps_all());
    ret.setZero();
    for (unsigned i = start_step(); i < end_step(); i++) {
        ret(i) = 1.0;
    }
    return ret;
}
unsigned ModelParams::Time::start_step() const {
    return (start-pre_start)/dt;
}
unsigned ModelParams::Time::steps_all() const {
    return (end-pre_start)/dt;
}
unsigned ModelParams::Time::steps() const {
    return (end-start)/dt;
}
Row ModelParams::Time::row_all() const {
    Row ret(1, steps_all());
    ret.setOnes();
    return ret;
}

RunVars::RunVars(ModelParams const& p) : orn(p), ln(p), pn(p), ffapl(p), kc(p),
    verbose(false), ready(false) {
}
RunVars::ORN::ORN(ModelParams const& p) :
    sims(get_nodors(p), Matrix(get_ngloms(p), p.time.steps_all())) {
}
RunVars::LN::LN(ModelParams const& p) :
    inhA{std::vector<Vector>(get_nodors(p), Row(1, p.time.steps_all()))},
    inhB{std::vector<Vector>(get_nodors(p), Row(1, p.time.steps_all()))} {
}
RunVars::PN::PN(ModelParams const& p) :
    wAPLPN( p.pn.n_total_boutons ? p.pn.preset_wAPLPN : get_ngloms(p), 1 ),
    wPNAPL( 1, p.pn.n_total_boutons ? p.pn.preset_wPNAPL : get_ngloms(p) ),
    wAPLPN_scale(1.0),
    wPNAPL_scale(1.0),
    sims(get_nodors(p), Matrix(get_ngloms(p), p.time.steps_all())),
    bouton_sims(get_nodors(p), Matrix(p.pn.n_total_boutons ? p.pn.n_total_boutons : 0,
        p.time.steps_all()
    )) {
}
RunVars::FFAPL::FFAPL(ModelParams const& p) :
    vm_sims(get_nodors(p), Row(1, p.time.steps_all())),
    coef_sims(get_nodors(p), Row(1, p.time.steps_all())) {
    for (auto& v : vm_sims) {
        v.setZero();
    }
}
RunVars::KC::KC(ModelParams const& p) :
    wPNKC(
        p.kc.wPNKC_one_row_per_claw
        // TODO is kc_ids.size() # claws? use a dedicated var to be more clear?
        // (already have nclaws_total? use that? or delete it?)
        ? int(p.kc.kc_ids.size())
        : int(p.kc.N),
        get_ngloms(p)
    ),

    // TODO are these always initialized correctly in case fit_sparseness is not called?
    // or is it always called at least once? add C++ check to ensure that, if currently
    // relying on my python code always doing that?
    //
    // TODO try to use something other than p.kc.kc_ids.size()?
    // kc_ids.size() should be total # of claws
    wAPLKC(p.kc.wPNKC_one_row_per_claw ? int(p.kc.kc_ids.size()) : int(p.kc.N), 1),
    wKCAPL(1, p.kc.wPNKC_one_row_per_claw ? int(p.kc.kc_ids.size()) : int(p.kc.N)),

    // TODO TODO on top of these, also allow alternative way to specify ratio
    // between these, rather than hardcoding them individually (and allow it to operate
    // at tuning then) (-> use for sensitivity analysis that doesn't need to check
    // sparsity in a separate step)
    // TODO TODO and same for wPNAPL and wAPLPL. maybe one for wAPLKC vs wAPLPN?
    // just need 3 total?
    // TODO TODO TODO single scale factor (default 1) for each weight vector, for
    // simplicity, rather than specifying ratios? (can i use current [initial?] scale
    // factors for that, as long as i change vector scaling to always start each w/ mean
    // of 1 before scaling [maybe accounting for unit # somehow too, after that, or in
    // initial normlization calc?])
    wAPLKC_scale(1.0),
    wKCAPL_scale(1.0),

    // TODO want this to always be shape of thr (probably)? or always # KCs (not #
    // claws?) matter (outside of [pretty much unused] n_claws_active_to_spike > 0 code?
    // test that code with this too?)?
    pks(p.kc.n_claws_active_to_spike > 0 ? int(p.kc.kc_ids.size()) : p.kc.N,
        get_nodors(p)
    ),
    // NOTE: n_claws_active_to_spike > 0 should also imply wPNKC_one_row_per_claw=true
    // kc_ids.size() should be total # of claws
    thr(p.kc.n_claws_active_to_spike > 0 ? int(p.kc.kc_ids.size()) : p.kc.N, 1),
    responses(p.kc.N, get_nodors(p)),
    spike_counts(p.kc.N, get_nodors(p)),

    vm_sims(p.kc.save_vm_sims ? get_nodors(p) : 0,
            Matrix(p.kc.N, p.time.steps_all())),
    spike_recordings(p.kc.save_spike_recordings ? get_nodors(p) : 0,
            Matrix(p.kc.N, p.time.steps_all())),
    nves_sims(p.kc.save_nves_sims ? get_nodors(p) : 0,
            Matrix(p.kc.N, p.time.steps_all())),
    inh_sims(p.kc.save_inh_sims ? get_nodors(p) : 0,
             Matrix(1, p.time.steps_all() )),
    apl_unit_inh_sims(
        p.kc.save_apl_unit_sims && p.kc.n_apl_units > 1 ? get_nodors(p) : 0,
        Matrix(p.kc.n_apl_units, p.time.steps_all())
    ),
    Is_sims(p.kc.save_Is_sims ? get_nodors(p) : 0, Matrix(1, p.time.steps_all() )),

    // TODO ever want these w/o #-boutons > 0? check preset_wAPLPN/etc instead?
    // (was getting out of range issues in some paths when i was setting len of these
    // std::vectors to 0 when not n_total_boutons > 0 though)
    // TODO TODO TODO should this not be of length equal to # KCs (/claws, when
    // appropriate), with decay applied for each? maybe 3 dimensions, w/ first dimension
    // either being that or 1 (then 1/#boutons, timepoints) (or maybe have 1/#boutons be
    // first, followed by # KCs/claws?)
    // TODO TODO did ann also have only one scalar across all KCs, at least?
    Is_from_kcs(p.kc.save_Is_sims ? get_nodors(p) : 0,
        Matrix(1, p.time.steps_all())
    ),
    Is_from_pns(p.kc.save_Is_sims ? get_nodors(p) : 0,
        Matrix(1, p.time.steps_all())
    ),

    // TODO TODO need this up here (in order for resize below to work? resize below even
    // working?) (maybe use 0 instead of p.kc.N, if resizing below does work w/ this [or
    // delete if it doesn't also require this line])
    // TODO TODO maybe temporarily just define new var for # claws, and use that here
    // (if i can't easily get some dynamic approach based on raw.size() below to work)
    // TODO default to some shape that effectively disables this if not in
    // one-row-per-claw case? or just assert that at runtime?
    // TODO rename to something w/ units? what are proper units (and do they make sense
    // as-is? does it really matter?)?
    claw_sims(p.kc.save_claw_sims ? get_nodors(p) : 0,
        Matrix(p.kc.N, p.time.steps_all())
    ),

    // TODO need? seems initialized in fit_sparsesness anyway.
    tuning_iters(0),

    tuning_successful(false),

    thr_sp_lr_coeff_to_tune_in_one_iter(0.0),
    sp_lr_coeff_to_tune_in_one_iter(0.0)
{
    if (p.kc.wPNKC_one_row_per_claw) {
        const auto& raw = p.kc.kc_ids;  // One body ID per claw
        claw_to_kc.resize(raw.size());

        // TODO just do at runtime? didn't seem to work up here (prob b/c need to resize
        // for each odor, not once on the outer vector of Matrix objects...?)?
        // TODO otherwise need to loop over claw_sims (std::vector of Matrix),
        // resizing reach Matrix to some 2d shape (currently doing inside sim_KC_layer)
        //claw_sims.resize(p.kc.save_claw_sims ? get_nodors(p) : 0, raw.size(),
        //    p.time.steps_all());

        std::unordered_map<unsigned, int> id2idx;
        // TODO better name (-> delete comment above check after loop)
        int nextIndex = 0;

        // TODO what is this doing?
        for (size_t i=0; i<raw.size(); ++i) {
            unsigned bid = raw[i];
            auto it = id2idx.find(bid);
            if (it == id2idx.end()) {
                id2idx[bid] = nextIndex;
                claw_to_kc(i) = nextIndex++;
            } else {
                claw_to_kc(i) = it->second;
            }
        }

        // Optional safety check: confirm number of unique KCs matches expected N
        check(nextIndex == int(p.kc.N));
    } else {
        claw_to_kc.resize(0);  // For clarity, make sure it's empty
    }
}

// TODO make matrix const? that limit anything outside of this fn?
bool all_nonneg(Matrix& mat) {
    // TODO this actually have any perfomance benefit over: (mat.array() >= 0).all()?
    // does Eigen evaluate >= 0 for all elements of matrix before all, or one-by-one
    // (terminating after first False)? benchmark, if not clear from docs?
    for (int i=0; i<mat.rows(); ++i) {
        for (int j=0; j<mat.cols(); ++j) {
            if (mat(i,j) < 0) {
                return false;
            }
        }
    }
    return true;
}

// TODO TODO do i need to support both std::vector<unsigned> and Eigen::VectorXi here,
// (or preferably just change claw_to_kc->vector (or Btn_to_pn to VectorXi))
//Eigen::VectorXd duplicate_vals_for_each_subunit_id(Eigen::VectorXd unit_vec, std::vector<unsigned>, )
//
// TODO vector and Vector have some consistent indexing syntax?
// TODO just want vector input/output always?
// TODO TODO should this not be a reference to unit_vec, like most other fns?
// maybe const too?
// TODO expose to python bindings, to test? or unit test in new C++ unit tests?
template<typename T>
Eigen::VectorXd duplicate_vals_for_each_subunit_id(Eigen::VectorXd unit_vec,
    T unit_id_for_each_subunit) {

    // TODO .size() available on both vector and Vector?
    const unsigned n_subunits = unit_id_for_each_subunit.size();
    check(n_subunits > unit_vec.size());

    // TODO assert anything on min/max of unit IDs? (start at 0, all < n_units?)
    // TODO assert none missing?

    check(!unit_vec.hasNaN());

    // TODO want to require N passed in, to initialize this? compute # of unique
    // unit_vec otherwise (optional N?)? assert N passed in (if available) matches #
    // unique values?
    Eigen::VectorXd subunit_vec = Eigen::VectorXd(n_subunits);
    subunit_vec.setConstant(NAN);
    for (unsigned i=0; i<n_subunits; i++) {
        // TODO try () or .at() instead?
        unsigned unit_idx = unit_id_for_each_subunit[i];

        subunit_vec[i] = unit_vec[unit_idx];
    }
    check(!subunit_vec.hasNaN());
    return subunit_vec;
}

// TODO maybe i want this to be refactored to share w/ a fn grouping over boutons
// too tho? even need a fn like that?
// TODO do we actually want to support input other than vectors? (could try
// template<typename T> if needed) don't think so tho
// TODO any reason i can't use const for rv here? (seems ok so far...)
// TODO expose to python bindings, to test? or unit test in new C++ unit tests?
/* Per-claw transfer of the claw>soma input: the offset p.kc.claw_thr (rectified, or a
 * softplus knee if p.kc.claw_thr_width > 0), plus p.kc.claw_thr_subgain * min(max(x, 0),
 * claw_thr) (the sub-threshold gain, if > 0), then the power transfer p.kc.claw_pow (about
 * p.kc.claw_pow_ref), and then the saturation p.kc.claw_sat. Returns `claws` unchanged if
 * all are off (claw_thr <= 0, claw_pow == 1, claw_sat <= 0). */
Eigen::VectorXd saturate_claws(ModelParams const& p, Eigen::VectorXd const& claws_in) {
    Eigen::VectorXd claws = claws_in;
    if (p.kc.claw_thr > 0) {
        double const g = p.kc.claw_thr_subgain;
        if (p.kc.claw_thr_width > 0) {
            // softplus knee of width w: w * log(1 + exp((x - thr) / w)); computed stably
            double const w = p.kc.claw_thr_width;
            Eigen::ArrayXd z = (claws.array() - p.kc.claw_thr) / w;
            Eigen::ArrayXd sub;
            if (g > 0) {
                sub = g * claws.array().max(0.0).min(p.kc.claw_thr);
            }
            claws = (w * (z.max(0.0) + (1.0 + (-z.abs()).exp()).log())).matrix();
            if (g > 0) {
                claws += sub.matrix();
            }
        } else if (g > 0) {
            // max(x - thr, 0) + g * min(y, thr), w/ y = max(x, 0), written as
            // y - (1 - g) * min(y, thr), so g = 1 gives y exactly (no rounding)
            Eigen::ArrayXd y = claws.array().max(0.0);
            claws = (y - (1.0 - g) * y.min(p.kc.claw_thr)).matrix();
        } else {
            claws = (claws.array() - p.kc.claw_thr).max(0.0).matrix();
        }
    }
    if (p.kc.claw_pow != 1.0) {
        // ref * (y / ref)^pow, w/ y = max(x, 0): claws at ref keep their value
        double const ref = p.kc.claw_pow_ref;
        claws = (ref * (claws.array().max(0.0) / ref).pow(p.kc.claw_pow)).matrix();
    }
    if (p.kc.claw_sat <= 0) {
        return claws;
    }
    if (p.kc.claw_sat_hard) {
        return claws.array().min(p.kc.claw_sat).matrix();
    }
    return (p.kc.claw_sat * (claws.array() / p.kc.claw_sat).tanh()).matrix();
}

Eigen::VectorXd sum_across_claws_within_each_kc(ModelParams const& p, RunVars const& rv,
    Eigen::VectorXd claw_vec) {
    // TODO check wPNKC_one_row_per_claw=true (should only be called then anyway...)?

    // TODO some way to avoid this needing to be computed each call (other than passing
    // in)? matter (prob not)?
    const unsigned n_claws = rv.kc.claw_to_kc.size();
    check(claw_vec.size() == n_claws);
    Eigen::VectorXd kc_vec = Eigen::VectorXd::Zero(p.kc.N);
    for (unsigned claw=0; claw<n_claws; ++claw) {
        unsigned kc = rv.kc.claw_to_kc[claw];
        // TODO what happens if claw_to_kc is set with signed values? should also be
        // checking it's >0 in python anyway... not sure claw_to_kc def in .hpp
        // currently enforces a certain type though (just Eigen::VectorXi currently)
        check(kc < p.kc.N);
        kc_vec[kc] += claw_vec(claw);
    }
    return kc_vec;
}

// TODO replace these two w/ appropriate type restrictions on all the relevant types?
// TODO TODO in the meantime, use these elsewhere as appropriate
void check_is_col(Matrix const& x) {
    check(x.cols() == 1);
    check(x.rows() > 1);
}
void check_is_row(Matrix const& x) {
    check(x.rows() == 1);
    check(x.cols() > 1);
}

// TODO add fn(s) for checking variables are either row/col vectors
// (use something in eigen for this already? or just use the appropriate eigen types to
// have compiler already recognize this [apparently there are options for row/col vec
// Matrices, so not just restricted to VectorXd]. would simplify things like computing
// dot products, or other fns expecting vector-like inputs)
void check_weights(ModelParams const& p, RunVars& rv) {
    check_is_col(rv.kc.wAPLKC);
    check_is_row(rv.kc.wKCAPL);

    // TODO move everything checking wPNKC to a check_weights fn, which then calls rest
    // of this code (moved to a check_APL_weights fn)? prob wouldn't save me enough to
    // matter

    if (!p.kc.wPNKC_one_row_per_claw) {
        check(p.kc.N > 1);
        check(rv.kc.wAPLKC.rows() == p.kc.N);
        check(rv.kc.wKCAPL.cols() == p.kc.N);
        // TODO check this is correct
        check(rv.kc.wPNKC.rows() == p.kc.N);
    } else {
        // TODO use something else for num_claws? refactor to consistently use the same
        // thing everywhere?
        unsigned num_claws = rv.kc.claw_to_kc.size();
        check(num_claws > 1);
        check(rv.kc.wAPLKC.rows() == num_claws);
        check(rv.kc.wKCAPL.cols() == num_claws);
        // TODO check this is correct
        check(rv.kc.wPNKC.rows() == num_claws);
    }
    check(!rv.kc.wPNKC.hasNaN());
    check(all_nonneg(rv.kc.wPNKC));

    // TODO also check weights aren't initially fully 0 anywhere?

    // TODO also check no +/- inf values? some builtin check for that, like np.isfinite?
    // TODO also check no values too large/small (partially, at least, to try to catch
    // initialization errors)?
    check(!rv.kc.wAPLKC.hasNaN());
    check(all_nonneg(rv.kc.wAPLKC));

    check(!rv.kc.wKCAPL.hasNaN());
    check(all_nonneg(rv.kc.wKCAPL));

    if (p.pn.n_total_boutons > 0) {
        check(p.pn.n_total_boutons > 1);

        if (p.pn.preset_wAPLPN) {
            check(rv.pn.wAPLPN.cols() == 1);
            check(rv.pn.wAPLPN.rows() == p.pn.n_total_boutons);

            check(!rv.pn.wAPLPN.hasNaN());
            check(all_nonneg(rv.pn.wAPLPN));
        }
        if (p.pn.preset_wPNAPL) {
            check(rv.pn.wPNAPL.rows() == 1);
            check(rv.pn.wPNAPL.cols() == p.pn.n_total_boutons);

            check(!rv.pn.wPNAPL.hasNaN());
            check(all_nonneg(rv.pn.wPNAPL));
        }
        // otherwise, initialized to a shape w/o #-boutons, in current code at least,
        // and don't think that can change in rest of C++ code
        check(p.kc.preset_wPNKC);

        check(rv.kc.wPNKC.cols() == p.pn.n_total_boutons);
        // TODO also assert ordering of #-glomeruli < #-boutons < #-claws? or have
        // elsewhere?
    } else {
        check(!p.pn.preset_wAPLPN);
        check(!p.pn.preset_wPNAPL);
    }
}

/* Checks variables for APL units (only relevant if p.kc.n_apl_units > 1). */
void check_apl_units(ModelParams const& p, RunVars const& rv) {
    unsigned const n_units = p.kc.n_apl_units;
    check(n_units > 1);
    check(p.kc.wPNKC_one_row_per_claw);

    Column const unit_ones = Column::Ones(n_units, 1);
    // fractions (of each claw/bouton's synapses w/ each unit) should be non-negative,
    // and sum to 1 for each claw/bouton (or 0, for those w/o any synapses)
    auto check_fracs = [](Matrix const& frac_sums) {
        check(((frac_sums.array() - 1.0).abs() < 1e-9 || frac_sums.array() == 0).all());
    };
    auto check_nonneg = [](SparseMatrix const& x) {
        check(x.nonZeros() == 0 || x.coeffs().minCoeff() >= 0);
    };

    unsigned const n_claws = rv.kc.claw_to_kc.size();
    check(rv.kc.wAPLKC_units.rows() == n_claws);
    check(rv.kc.wAPLKC_units.cols() == n_units);
    check_nonneg(rv.kc.wAPLKC_units);
    check_fracs(rv.kc.wAPLKC_units * unit_ones);

    check(rv.kc.wKCAPL_units.rows() == n_units);
    check(rv.kc.wKCAPL_units.cols() == n_claws);
    check_nonneg(rv.kc.wKCAPL_units);
    check_fracs(unit_ones.transpose() * rv.kc.wKCAPL_units);

    if (p.pn.preset_wAPLPN) {
        check(rv.pn.wAPLPN_units.rows() == p.pn.n_total_boutons);
        check(rv.pn.wAPLPN_units.cols() == n_units);
        check_nonneg(rv.pn.wAPLPN_units);
        check_fracs(rv.pn.wAPLPN_units * unit_ones);
    }
    if (p.pn.preset_wPNAPL) {
        check(rv.pn.wPNAPL_units.rows() == n_units);
        check(rv.pn.wPNAPL_units.cols() == p.pn.n_total_boutons);
        check_nonneg(rv.pn.wPNAPL_units);
        check_fracs(unit_ones.transpose() * rv.pn.wPNAPL_units);
    }

    SparseMatrix const& coupling = rv.kc.apl_unit_coupling;
    check(coupling.rows() == n_units);
    check(coupling.cols() == n_units);
    check_nonneg(coupling);
    check(Matrix(coupling.diagonal()).isZero());
    SparseMatrix const asymmetry = coupling - SparseMatrix(coupling.transpose());
    check(asymmetry.norm() <= 1e-9 * (1 + coupling.norm()));

    // APL unit potentials are integrated w/ forward Euler. as long as each unit's next
    // potential is a non-negative combination of current potentials (and inputs),
    // potentials stay non-negative (as inhibition should be), and the integration is
    // stable.
    double const max_coupling_sum = (coupling * unit_ones).maxCoeff();
    double const step = p.time.dt / p.kc.apl_taum * (1 + max_coupling_sum);
    if (step > 1) {
        std::string msg = cat("APL unit coupling too strong to simulate (max total "
            "coupling of one unit=", max_coupling_sum, ", p.time.dt=", p.time.dt,
            ", p.kc.apl_taum=", p.kc.apl_taum, "). need p.time.dt / p.kc.apl_taum * "
            "(1 + max total coupling of one unit) <= 1"
        );
        rv.log(msg);
        throw std::invalid_argument(msg);
    }
}

/* Checks parameters / weights for KC-KC inhibition (only relevant if
 * p.kc.use_kc_kc_inh=true). */
void check_kc_kc_inh(ModelParams const& p, RunVars const& rv) {
    check(p.kc.use_kc_kc_inh);
    // KC-KC inhibition acts on (somatic) Vm, which does not determine spiking if
    // n_claws_active_to_spike > 0
    check(p.kc.n_claws_active_to_spike <= 0);
    check(p.kc.kc_kc_tau > 0);
    // so the forward Euler filter (in sim_KC_layer) is stable and stays non-negative
    check(p.time.dt <= p.kc.kc_kc_tau);

    SparseMatrix const& w = rv.kc.wKCKC;
    check(w.rows() == Eigen::Index(p.kc.N));
    check(w.cols() == Eigen::Index(p.kc.N));
    if (w.nonZeros() > 0) {
        check(w.coeffs().allFinite());
        // (negative weights are KC-KC excitation, through the same term)
        if (!p.kc.allow_negative_kc_kc) {
            check(w.coeffs().minCoeff() >= 0);
        }
    }
}

/* Checks parameters / weights of the feedback cells (e.g. MB-C1; only relevant if
 * p.kc.use_mbc1=true). */
void check_mbc1(ModelParams const& p, RunVars const& rv) {
    check(p.kc.use_mbc1);
    // (acts on somatic Vm, which does not determine spiking if
    // n_claws_active_to_spike > 0)
    check(p.kc.n_claws_active_to_spike <= 0);
    check(p.kc.mbc1_tau > 0);
    // so the forward Euler filter (in sim_KC_layer) is stable and stays non-negative
    check(p.time.dt <= p.kc.mbc1_tau);
    // (also false for NaN)
    check(std::isfinite(p.kc.mbc1_thr) && p.kc.mbc1_thr >= 0);

    Matrix const& w_in = rv.kc.wKCMBC1;
    Matrix const& w_out = rv.kc.wMBC1KC;
    check(w_in.rows() >= 1);
    check(w_in.cols() == Eigen::Index(p.kc.N));
    check(w_out.rows() == Eigen::Index(p.kc.N));
    check(w_out.cols() == w_in.rows());
    check(w_in.allFinite() && w_out.allFinite());
    check(w_in.minCoeff() >= 0 && w_out.minCoeff() >= 0);
}

/* Whether the odor-specific external inhibition of KCs (rv.kc.ext_inh) / boutons
 * (rv.pn.bouton_ext_inh) is in use (i.e. the matrix is not empty). */
bool use_kc_ext_inh(RunVars const& rv) {
    return rv.kc.ext_inh.rows() > 0 || rv.kc.ext_inh.cols() > 0;
}
bool use_bouton_ext_inh(RunVars const& rv) {
    return rv.pn.bouton_ext_inh.rows() > 0 || rv.pn.bouton_ext_inh.cols() > 0;
}

void check_ext_inh(ModelParams const& p, RunVars const& rv) {
    // (also false for NaN)
    check(std::isfinite(p.kc.ext_inh_scale) && p.kc.ext_inh_scale >= 0);
    if (use_kc_ext_inh(rv)) {
        Matrix const& w = rv.kc.ext_inh;
        check(w.rows() == Eigen::Index(p.kc.N));
        check(w.cols() == Eigen::Index(get_nodors(p)));
        check(w.allFinite());
        check(w.minCoeff() >= 0);
        // (acts on somatic Vm, which does not determine spiking if
        // n_claws_active_to_spike > 0)
        check(p.kc.n_claws_active_to_spike <= 0);
    }
    if (use_bouton_ext_inh(rv)) {
        Matrix const& w = rv.pn.bouton_ext_inh;
        check(p.pn.n_total_boutons > 0);
        check(w.rows() == Eigen::Index(p.pn.n_total_boutons));
        check(w.cols() == Eigen::Index(get_nodors(p)));
        check(w.allFinite());
        check(w.minCoeff() >= 0);
    }
}

/* Checks the KC refractory period, spike-frequency adaptation and threshold
 * accommodation parameters (p.kc.refractory_period, p.kc.adapt_inc, p.kc.adapt_tau,
 * p.kc.accom_k, p.kc.accom_tau). */
void check_kc_spiking(ModelParams const& p) {
    // (also false for NaN)
    check(std::isfinite(p.kc.refractory_period) && p.kc.refractory_period >= 0);
    check(std::isfinite(p.kc.adapt_inc) && p.kc.adapt_inc >= 0);
    if (p.kc.adapt_inc > 0) {
        check(std::isfinite(p.kc.adapt_tau) && p.kc.adapt_tau > 0);
        // (adaptation raises the somatic threshold, which does not determine spiking if
        // n_claws_active_to_spike > 0)
        check(p.kc.n_claws_active_to_spike <= 0);
    }
    check(std::isfinite(p.kc.accom_k) && p.kc.accom_k >= 0);
    if (p.kc.accom_k > 0) {
        check(std::isfinite(p.kc.accom_tau) && p.kc.accom_tau > 0);
        // (as for adaptation)
        check(p.kc.n_claws_active_to_spike <= 0);
    }
}

double apl_curve(ModelParams const& p, double A) {
    double const ref = p.kc.apl_curve_ref;
    double const thr = p.kc.apl_curve_thr;
    double x = A;
    if (thr > 0) {
        x = (A - thr * ref) / (1.0 - thr);
    }
    // (also 0 for NaN)
    if (!(x > 0)) {
        return 0.0;
    }
    double const b = x / ref;
    // (exactly 1 at n = 1, so the linear setting returns x, i.e. A, exactly)
    double const bn1 = std::pow(b, p.kc.apl_curve_n - 1.0);
    if (std::isinf(p.kc.apl_curve_ceiling)) {
        return x * bn1;
    }
    // x * b^(n-1) / (h + (1 - h) * b^n), in a form finite for any finite x
    double const h = 1.0 - 1.0 / p.kc.apl_curve_ceiling;
    return x / (h / bn1 + (1.0 - h) * b);
}

void check_apl_curve_values(ModelParams const& p) {
    // (also false for NaN)
    check(std::isfinite(p.kc.apl_curve_ref) && p.kc.apl_curve_ref > 0);
    check(std::isfinite(p.kc.apl_curve_n) && p.kc.apl_curve_n > 0);
    // (inf: no ceiling)
    check(p.kc.apl_curve_ceiling > 1);
    check(std::isfinite(p.kc.apl_curve_thr) && p.kc.apl_curve_thr >= 0 &&
        p.kc.apl_curve_thr < 1
    );
}

/* Checks the APL curve's parameters, if either switch is on (see p.kc.apl_curve_claws).
 */
void check_apl_curve(ModelParams const& p) {
    if (!p.kc.apl_curve_claws && !p.kc.apl_curve_boutons) {
        return;
    }
    check_apl_curve_values(p);
    if (p.kc.apl_curve_boutons) {
        // (no APL>bouton inhibition to curve otherwise)
        check(p.pn.preset_wAPLPN);
    }
}

/* Number of steps after a KC spike during which the KC is refractory (Vm held at 0, no
 * spike possible): ceil(refractory_period / dt) - 1, so the next spike is at least
 * refractory_period after the last one; 0 (no change) for refractory_period <= dt. */
unsigned kc_refractory_steps(ModelParams const& p) {
    if (!(p.kc.refractory_period > 0)) {
        return 0;
    }
    // (the small tolerance keeps e.g. 3e-3 / 0.5e-3 at 6 steps despite rounding)
    double const n = std::ceil(p.kc.refractory_period / p.time.dt - 1e-9);
    return n > 1 ? unsigned(n) - 1 : 0;
}

void split_regular_csv(std::string const& str, std::vector<std::string>& vec) {
    int seg = 0;
    std::string growing;
    for (char ch : str) {
        if (ch == ',') {
            vec[seg++] = growing;
            growing = "";
        }
        else {
            growing += ch;
        }
    }
    vec[vec.size()-1] = growing;
}

/* Helper function for load_hc_data(). */
void load_hc_data_line(
        std::string const& line, std::vector<std::string>& segs,
        Matrix& out, unsigned col) {
    unsigned const N_HC_GLOMS  = 23;
    split_regular_csv(line, segs);
    unsigned g8fix = 0; // decrement the column ID of odors after glom 8
    for (unsigned glom = 0; glom < N_HC_GLOMS+1; glom++) {
        /* Ignore the 8th glom column (Kennedy does this). */
        if (glom == 7) {
            g8fix = 1;
            continue;
        }

        out(glom-g8fix, col) = std::stod(segs[glom+2]);
    }
}
// TODO install hc_data.csv to fixed path by python, and reference that path here? have
// at fixed path relative to .so file installed w/ python bindings (if there's an easy
// way to get path of .so file being run)?
void load_hc_data(ModelParams& p, std::string const& fpath) {
    unsigned const N_HC_ODORS  = 110; // all original HC odors
    unsigned const N_HC_GLOMS  = 23;  // all good HC gloms
    unsigned const N_ODORS_ALL = 186; // all odors in Kennedy's HC data file

    // TODO is it an issue if input data exceeds these sizes? or where else if resizing
    // happening? just setting directly via pybind11 work? add tests to check?
    p.orn.data.delta.resize(N_HC_GLOMS, N_HC_ODORS);
    p.orn.data.spont.resize(N_HC_GLOMS, 1);

    std::ifstream fin(fpath);
    std::string line;

    /* Discard the first two (header) lines. */
    std::getline(fin, line);
    std::getline(fin, line);

    /* Read the rest of the lines (except the last one). */
    std::vector<std::string> segs(N_HC_GLOMS+2+1); // 2 ID cols, 1 bad glom col
    for (unsigned odor = 0; odor < N_ODORS_ALL; odor++) {
        std::getline(fin, line);

        /* We need to read to the end of the file, but we aren't interested in
         * any of the the non-HC odors. */
        if (odor >= N_HC_ODORS) continue;

        /* Parse and store data. */
        load_hc_data_line(line, segs, p.orn.data.delta, odor);
    }

    /* Load the spontaneous rates line. */
    std::getline(fin, line);
    load_hc_data_line(line, segs, p.orn.data.spont, 0);

    /* Load connectivity distribution data. */
    p.kc.cxn_distrib.resize(1, N_HC_GLOMS);
    // TODO move cxn_distrib init to default params (out from load_hc_data at least)?
    // or move to separate fn to just init that (and only call that fn, not
    // load_hc_data, for cases in mb_model where we only need cxn_distrib)?
    // TODO check these values against values parsed from Caron 2013 supplementary table
    // 1? would need to OCR... (+ use that to define for more than the hallem glomeruli?
    // or at least save that as a CSV somewhere, for use in al_analysis.mb_model, if not
    // in here?)
    /* Data presumably taken from some real measurements.
     * Taken from Kennedy source. */
    p.kc.cxn_distrib <<
        2.0, 24.0, 4.0, 30.0, 33.0, 8.0, 0.0,
        // no #8!
        29.0, 6.0, 2.0, 4.0, 21.0, 18.0, 4.0,
        12.0, 21.0, 10.0, 27.0, 4.0, 26.0, 7.0,
        26.0, 24.0;
}

void smoothts_exp(Matrix& vin, double wsize) {
    double extarg = wsize;
    if (wsize > 1.0) {
        extarg = 2.0/(wsize+1.0);
    }
    for (int i = 1; i < vin.cols(); i++) {
        vin.col(i) = extarg*vin.col(i) + (1-extarg)*vin.col(i-1);
    }
}

void add_randomly(std::function<double()> rng, Matrix& out) {
    for (unsigned i = 0; i < out.rows(); i++) {
        for (unsigned j = 0; j < out.cols(); j++) {
            out(i, j) += rng();
        }
    }
}

double ffapl_coef_gini(ModelParams const& p, Column const& pn, Column const& spont) {
    Column src;
    if (p.ffapl.gini.source == "=")
        src = pn;
    else if (p.ffapl.gini.source == "-spont")
        src = pn-spont;
    else if (p.ffapl.gini.source == "/spont")
        src = pn.array()/spont.array();
    else if (p.ffapl.gini.source == "(-s)/s")
        src = (pn-spont).array()/spont.array();
    else
        return 1.0;

    double mu = src.mean();
    if (abs(mu) < 1e-5)
        return 1.0;

    int n = src.size();
    double g = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            g += abs(src(i)-src(j));
        }
    }

    double dn = double(n);
    g = 1.0 - p.ffapl.gini.a*g/(2.0*dn*dn*mu);
    if (g < 0.0)
        g = 0.0;

    return g;
}

double ffapl_coef_lts(ModelParams const& p,
        Column const& pn, Column const& spont) {
    Column delta = pn-spont;
    delta = (delta.array() < 0).select(0, delta);

    // TODO why need this special case? something blow up as difference gets small?
    if ((delta.array()/spont.array()).abs().maxCoeff() < 0.05) {
        // <5% change from spont in all channels
        return 1.0;
    }

    double L = pow(delta.sum(), 2.0)/(delta.array()*delta.array()).sum();
    L =  (1.0 - L/delta.size())/(1.0 - 1.0/delta.size());
    if (isnan(L)) {
        L = 1.0;
    }

    double m = p.ffapl.lts.m;
    return m + L*(1.0-m);
}

void build_wPNKC_from_cxnd(
        Matrix& w, unsigned nc, Row const& cxnd, double drop_prop) {
    w.setZero();
    std::vector<double> flat(cxnd.size());
    double sum = 0;
    for (unsigned i = 0; i < cxnd.size(); i++) {
        flat[i] = cxnd(0, i);
        sum += flat[i];
    }
    flat.push_back(drop_prop*sum/(1.0-drop_prop));
    std::discrete_distribution<int> dd(flat.begin(), flat.end());
    for (unsigned kc = 0; kc < w.rows(); kc++) {
        for (unsigned claw = 0; claw < nc; claw++) {
            int idx = dd(g_randgen);
            if (idx < cxnd.size()) {
                w(kc, idx) += 1.0;
            }
        }
    }
}

void build_wPNKC(ModelParams const& p, RunVars& rv) {
    if (p.kc.preset_wPNKC) {
        return;
    }
    if (p.kc.seed != 0) {
        g_randgen.seed(p.kc.seed);
        rv.log(cat("build_wPNKC: g_randgen seed=", p.kc.seed ));
    }
    unsigned nc = p.kc.nclaws;
    double pdp = p.kc.pn_drop_prop;
    if (p.kc.uniform_pns) {
        rv.log("building UNIFORM connectivity matrix");
        // TODO also log nc? other things? what's going on w/ seed?
        // TODO can i even repro old checks against matt's stuff from model_test.py?

        // TODO delete
        rv.log(cat("get_ngloms: ", get_ngloms(p) ));
        // should be N KCs
        rv.log(cat("wPNKC.rows(): ", rv.kc.wPNKC.rows() ));
        // should be same as get_ngloms(p)?
        rv.log(cat("wPNKC.cols(): ", rv.kc.wPNKC.cols() ));
        //
        Row cxnd(1, get_ngloms(p));
        cxnd.setOnes();
        // TODO modify to add logging / duplicate up here to inspect output of rng
        build_wPNKC_from_cxnd(rv.kc.wPNKC, nc, cxnd, pdp);
    }
    else {
        rv.log("building WEIGHTED connectivity matrix");
        build_wPNKC_from_cxnd(rv.kc.wPNKC, nc, p.kc.cxn_distrib, pdp);
    }
    // TODO what is this doing? currents size an issue?
    // .currents not referenced anywhere else anyway...
    if (p.kc.currents.size()) {
        // TODO delete (not actually running anyway)
        rv.log("multiplying wPNKC by kc.currents.asDiagonal()");
        //

        rv.kc.wPNKC *= p.kc.currents.asDiagonal();
        // TODO delete. did i add this line or was it from matt? i assume it's equiv to
        // above?
        //rv.kc.wPNKC = rv.kc.wPNKC.array().colwise() * p.kc.currents.array();
    }
}

// TODO assert actually >1 rows and 1 column for output?
Column sample_PN_spont(ModelParams const& p, RunVars const& rv) {
    /* Sample from halfway between time start and stim start to stim start. */
    unsigned sp_t1 =
        p.time.start_step()
        + unsigned((p.time.stim.start-p.time.start)/(2*p.time.dt));
    // TODO use p.time.stim.start_step() instead? should be same (was in first case i
    // checked, and don't think that would change)
    unsigned sp_t2 =
        p.time.start_step()
        + unsigned((p.time.stim.start-p.time.start)/(p.time.dt));
    int row_dim;
    // TODO also assert pn_spont (below, before expanding to # boutons) intially has
    // this as one of the dimension sizes?
    row_dim = get_ngloms(p);

    // only odors in sim_only have had their PN activity simulated (others may be
    // uninitialized, e.g. extra_orn_deltas odors not in sim_only)
    std::vector<unsigned> simlist = get_simlist(p);
    Column pn_spont;
    pn_spont = rv.pn.sims[simlist[0]].block(0, sp_t1, row_dim, sp_t2-sp_t1).rowwise().mean();

    // TODO delete eventually?
    //
    // checking that it doesn't matter which odor index we use (check all simulated
    // odors against first)
    for (unsigned i : simlist) {
        // TODO TODO TODO (still?) why was this failing in test_apl_weights_osm (in
        // first run_KC_sims call in this test itself, w/ regen=True [+
        // tune_apl_weights=false], w/ wAPLKC all set to 0)?
        Column odor_pn_spont =
            rv.pn.sims[i].block(0, sp_t1, row_dim, sp_t2-sp_t1).rowwise().mean();

        bool all_eq_1st = (odor_pn_spont.array() == pn_spont.array()).all();
        if (!all_eq_1st) {
            rv.log(cat("odor ", i, " spontaneous PN activity differs from odor ",
                simlist[0], ". pn means: ", odor_pn_spont.transpose()
            ));
        }
        check(all_eq_1st);
    }

    if (p.pn.n_total_boutons > 0) {
        // TODO assert min/max unchanged after (mainly to check for uninitialized
        // stuff / similar bugsd in duplicate_vals... move check in to there?)?
        // TODO also make this a Matrix of shape (n, 1), for consistency? (currently
        // will be a vector)
        // TODO TODO TODO test Btn_to_pn is doing what i want (and combination w/
        // pn_to_kc_drive_at_t [which uses rv.pn.pn_to_Btns] is also producing
        // bouton_sims that make sense)
        // TODO TODO change def of this fn and pass by reference instead (like most
        // other things)
        // TODO TODO TODO TODO test that establishes this indexing is correct
        // (and does it matter that i'm now sorting wPNKC columns? that change anything
        // at all? maybe breaks things?)
        // TODO TODO TODO TODO why is this not also being called on evoked pn activity?
        // how is expansion happening there?
        pn_spont = duplicate_vals_for_each_subunit_id(pn_spont, rv.pn.Btn_to_pn);
        check(pn_spont.size() == p.pn.n_total_boutons);
    }
    return pn_spont;
}

/* Steady-state available fraction of each bouton's vesicle pool (see p.pn.bouton_ves_p),
 * for constant release-driving rates `rates` (one per bouton; clipped at 0). */
Column bouton_pool_steady_state(ModelParams const& p, Column const& rates) {
    return (1.0 / (
        1.0 + p.pn.bouton_ves_p * p.pn.bouton_tau_r * rates.array().max(0.0)
    )).matrix();
}

// TODO can i also specify shape of output type here? just assert within? or take ref to
// claw_drive, and set into that, rather than returning?
/* `bouton_inh` is APL inhibition onto each bouton (only used if p.pn.preset_wAPLPN).
 * `bouton_pool` / `bouton_rate_prev` are each bouton's available vesicle pool fraction
 * and release-driving (un-depleted) rate at t-1, both updated to step t here (only used
 * if p.pn.bouton_ves_p > 0). `bouton_ext_inh` is the (scaled) external inhibition of
 * each bouton at step t (see rv.pn.bouton_ext_inh), or empty if none. */
Eigen::VectorXd pn_to_kc_drive_at_t(ModelParams const& p, RunVars const& rv,
    Matrix const& pn_t, unsigned t, Matrix& bouton_sims, Column const& bouton_inh,
    Column& bouton_pool, Column& bouton_rate_prev, Column const& bouton_ext_inh) {
    // TODO what happens if we initialize to one size, and then set with rvalue
    // that is another size? (or e.g. a matrix) err hopefully? or need to add
    // checks that size is as expected, even if predefining size?
    // TODO rename from claw_drive? at least pn_drive is sorta generic?
    Eigen::VectorXd claw_drive(rv.kc.wPNKC.rows());
    if (p.pn.n_total_boutons > 0) {
        // nevermind, pn_t.rows() is still # glomeruli here
        // # boutons
        check(bouton_sims.rows() == p.pn.n_total_boutons);
        // duplicated, but that's fine
        check(get_ngloms(p) < p.pn.n_total_boutons);
        check(get_ngloms(p) == pn_t.rows());
        // TODO also assert matches wPNKC

        // # timepoints
        check(bouton_sims.cols() == pn_t.cols());
        // should always have more timepoints than boutons (but mainly just want to
        // check they are different numbers, so there is 0 ambiguity about which
        // dimension is # boutons)
        check(bouton_sims.rows() < bouton_sims.cols());

        // should be initialized to NaN
        check(bouton_sims.col(t).array().isNaN().all());

        // TODO also support bouton_sims in wPNKC_one_row_per_claw=false case?
        // (prob not)
        // TODO be clear (in comment) about what possible interpretation for
        // pn_t.rows() are (and pn_t.cols() are always # timesteps, right?)
        // TODO refactor to use that duplicate_... fn?
        for (unsigned i=0; i<pn_t.rows(); i++) {
            // TODO TODO add some unit test that if i construct input w/ 2
            // glomeruli (one silent to odor, another active to it), only boutons from
            // the active one get activity in their dynamics (for large enough number,
            // maybe in random order of boutons, to be convincing. maybe a couple
            // responding and non-responding glomeruli, each)
            //
            // TODO (delete) should it really not be just directly relaying pn_t (which
            // was already expanded to # boutons [no it wasn't. that was just for inh
            // calc], presumably in order matching wPNKC?)
            std::vector<unsigned> btn_indices = rv.pn.pn_to_Btns[i];
            unsigned n_glom_boutons = btn_indices.size();
            // TODO duplicate in python check in advance?
            check(n_glom_boutons > 0);
            for (const unsigned& btn_idx : btn_indices) {
                // to make sure that, if we are setting bouton_sims, that they are not
                // already initialized. this fn should be called before other
                // processing on bouton_sims (i.e. that adds the APL inhibition)
                check(isnan(bouton_sims(btn_idx, t)));
                // TODO log shapes and indices here, at least on first iteration, to
                // check? (assert some things instead? before loop, if bouton_sims
                // passed)
                bouton_sims(btn_idx, t) = pn_t(i, t);
            }
        }
        // should check that we at least set all values in this column (since
        // initialized to NaN before)
        check(!bouton_sims.col(t).array().isNaN().any());
        // TODO delete (above should work, and matches preceeding check better)
        check(!bouton_sims.col(t).hasNaN());

        // odor-specific external inhibition of bouton output (rv.pn.bouton_ext_inh),
        // clipped at 0, before APL>bouton inhibition and vesicle depletion
        if (bouton_ext_inh.size() > 0) {
            bouton_sims.col(t) = (
                bouton_sims.col(t) - bouton_ext_inh
            ).array().max(0.0).matrix();
        }

        // currently checking that wPNKC_one_row_per_claw=true, if either
        // preset_w[APLPN|PNAPL]=true (at top of run_KC_sims)
        if (p.pn.preset_wAPLPN) {
            // TODO assert bouton_sims.col(t) is all not NaN / whatever here
            // (non-0, if initialized that way)?

            // TODO TODO TODO fix. failing in current:
            // prat-claws_True__prat-boutons_True__pn-claw-to-apl_True__
            // allow-net-inh-per-claw_True__connectome-APL_True
            // ...when tuned on megamat from model_yang_mixtures.py
            // (had i really not tested this combo before tho? happens on first tuning
            // iteration)
            if (bouton_inh.minCoeff() < 0) {
                // check below will abort (inside parallel region), so log values first
                rv.log(cat("t: ", t, " min bouton_inh: ", bouton_inh.minCoeff()));
            }
            check(bouton_inh.minCoeff() >= 0);

            // TODO TODO also experiment w/ subtracting spont from bouton_sims?
            // or maybe doing something like that in claws instead?

            if (!p.pn.bouton_inh_divisive) {
                // TODO refactor to share w/ wAPLKC?
                // TODO replace w/ -= syntax?
                bouton_sims.col(t) = bouton_sims.col(t) - bouton_inh;
            } else {
                // divisive (presynaptic gain reduction): r / (1 + max(i, 0))
                bouton_sims.col(t) = (bouton_sims.col(t).array() /
                    (1.0 + bouton_inh.array().max(0.0))
                ).matrix();
            }
            //
            // TODO refactor to share w/ wAPLKC below
            // TODO see other comment about `auto const` issue
            auto const bouton_sims_lt0 = bouton_sims.col(t).array() < 0;
            //auto const bouton_sims_lt0 = (bouton_sims.col(t).array() < 0).eval();
            // replace per-bouton sims to min of 0
            bouton_sims.col(t) = bouton_sims_lt0.select(0.0, bouton_sims.col(t));
            // TODO make conditional (/delete)
            check(bouton_sims.col(t).minCoeff() >= 0);
            //
        }

        if (p.pn.bouton_ves_p > 0) {
            // pool at t, from pool and release-driving rate at t-1 (forward Euler)
            bouton_pool += p.time.dt * (
                (1.0 - bouton_pool.array()) / p.pn.bouton_tau_r -
                p.pn.bouton_ves_p * bouton_rate_prev.array() * bouton_pool.array()
            ).matrix();
            bouton_pool = bouton_pool.array().max(0.0).min(1.0).matrix();

            bouton_rate_prev = bouton_sims.col(t).array().max(0.0).matrix();
            bouton_sims.col(t) = bouton_sims.col(t).cwiseProduct(bouton_pool);
        }

        // TODO what happens if RHS (of assignment) is ever not same shape as claw_drive
        // is defined w/ above? test?
        // TODO TODO test this is correct (already established in test dynamics
        // indexing, or somewhere else? still true now that i'm sorting wPNKC columns)
        claw_drive = rv.kc.wPNKC * bouton_sims.col(t);

        // TODO TODO TODO this actually working? seems i still have NaN in output
        // (raster map plotting of bouton_sims failing b/c NaN)? is it not taking path i
        // think? or some other use of NaN bouton_sims?
        // TODO TODO TODO log shape of this vs bouton_sims.col(t)?
        // TODO delete eventually
        check(!claw_drive.hasNaN());
        check(!claw_drive.array().isNaN().any());
    } else {
        // TODO what happens if RHS (of assignment) is ever not same shape as claw_drive
        // is defined w/ above? test?
        claw_drive = rv.kc.wPNKC * pn_t.col(t);
    }
    return claw_drive;
}

double pre_apl_sp_target(ModelParams const& p) {
    return p.kc.sp_target * p.kc.sp_factor_pre_apl;
}

// TODO assert actually >1 rows and 1 column for output?
Column choose_KC_thresh_uniform(
        ModelParams const& p, Matrix& KCpks, Column const& spont_in) {

    double thr_const;

    // TODO <= 0, for consistency?
    if (p.kc.n_claws_active_to_spike < 0) {
        unsigned tlist_sz = KCpks.cols();
        KCpks.resize(1, KCpks.size());                     // flatten
        std::sort(KCpks.data(), KCpks.data()+KCpks.size(),
                [](double a, double b){return a>b;});      // dec. order

        // TODO log what we would get if we used values +/- 1 from the index used for
        // KCpks? (to try to figure out limits of precision in sparsity achievable
        // through setting threshold alone)
        thr_const = KCpks(std::min(
            int(pre_apl_sp_target(p) * double(p.kc.N*tlist_sz)),
            int(p.kc.N*tlist_sz)-1));

    // TODO delete. if i implement automatic threshold picking for this case, move into
    // fit_sparseness, or a separate fn called from there. if just going to keep
    // hardcoding, move that into python, and require fixed_thr == 'fixed' (rather than
    // allowing == 'uniform) in C++
    } else {
        //
        // final sparsity (w/ n_claws_active_to_spike=2): 0.217
        //thr_const = 20;
        //
        // final sparsity (w/ n_claws_active_to_spike=2): 0.1507
        //thr_const = 40;
        //
        // final sparsity (w/ n_claws_active_to_spike=2): 0.109 (within tolerance of
        // 0.1)
        // WORKS FOR =2
        //thr_const = 60;

        // WORKS FOR =3
        thr_const = 40;

        // TODO will i need (or will it be much easier) to implement something
        // iterative? want separate (more stringent) tolerance parameter for this step?
        // (can probably binary search between min and max claw spontaneous activities)
    }
    return thr_const + spont_in.array()*2.0;
}

// TODO assert actually >1 rows and 1 column for output?
Column choose_KC_thresh_homeostatic(
        ModelParams const& p, Matrix& KCpks, Column const& spont_in) {
    /* Basically do the same procedure as the uniform algorithm, but do it for
     * each KC (row) separately instead of all together.
     * To sort each row in place, we first flatten the entire list, and then
     * sort portions of it in place. This is an unfortunate consequence of the
     * lack of stl iterators in Eigen <=3.4. */
    Column thr = 2.0*spont_in;
    unsigned cols = KCpks.cols();
    unsigned wanted = pre_apl_sp_target(p) * double(cols);
    KCpks.transposeInPlace();
    KCpks.resize(1, KCpks.size());
    /* Choose a threshold for each KC by inspecting its sorted responses. */
    for (unsigned i = 0; i < p.kc.N; i++) {
        unsigned offset = i*cols;
        std::sort(KCpks.data()+offset, KCpks.data()+offset+cols,
                std::greater<double>());
        thr(i) += KCpks(offset+wanted);
    }
    return thr;
}

// TODO assert actually >1 rows and 1 column for output?
Column choose_KC_thresh_mixed(
        ModelParams const& p, Matrix& KCpks, Column const& spont_in) {
    /* Just average uniform and homeostatic thresholding. */
    // choose_KC_thresh_X methods mess with KCpks, so we have to give them each
    // their own.
    Matrix& KCpks1 = KCpks;
    Matrix KCpks2 = KCpks;
    Column uniform = choose_KC_thresh_uniform(p, KCpks1, spont_in);
    Column hstatic = choose_KC_thresh_homeostatic(p, KCpks2, spont_in);
    return (uniform+hstatic)/2.0;
}

void log_stats(RunVars& rv, Matrix x, std::string name) {
    rv.log(cat(name, " min=", x.minCoeff(), " max=", x.maxCoeff(), " mean=", x.mean()));
}

void log_apl_weights(ModelParams const& p, RunVars& rv) {
    rv.log(cat("rv.kc.wAPLKC mean: ", rv.kc.wAPLKC.mean()));
    rv.log(cat("rv.kc.wKCAPL mean: ", rv.kc.wKCAPL.mean()));
    if (p.pn.preset_wAPLPN) {
        rv.log(cat("rv.pn.wAPLPN mean: ", rv.pn.wAPLPN.mean()));
    }
    if (p.pn.preset_wPNAPL) {
        rv.log(cat("rv.pn.wPNAPL mean: ", rv.pn.wPNAPL.mean()));
    }
    rv.log(cat("rv.kc.wAPLKC_scale: ", rv.kc.wAPLKC_scale));
    rv.log(cat("rv.kc.wKCAPL_scale: ", rv.kc.wKCAPL_scale));
    if (p.pn.preset_wAPLPN) {
        rv.log(cat("rv.pn.wAPLPN_scale: ", rv.pn.wAPLPN_scale));
    }
    if (p.pn.preset_wPNAPL) {
        rv.log(cat("rv.pn.wPNAPL_scale: ", rv.pn.wPNAPL_scale));
    }
}

/* Returns `w` multiplied by one factor, such that its entries sum to `target_sum`
 * (or `w` unchanged, if it sums to 0). */
Matrix normalized_apl_weights(Matrix const& w, double target_sum) {
    double sum = w.sum();
    if (sum == 0) {
        return w;
    }
    check(sum > 0);
    return w * (target_sum / sum);
}

/* Returns KC<>APL weight vector (shape of `w`) with each KC's total weight equal to 1
 * (split evenly across its claws, if wPNKC_one_row_per_claw=true). */
Matrix uniform_kc_apl_weights(ModelParams const& p, RunVars const& rv, Matrix const& w) {
    Matrix uniform = Matrix::Ones(w.rows(), w.cols());
    if (p.kc.wPNKC_one_row_per_claw) {
        for (unsigned claw=0; claw<rv.kc.claw_to_kc.size(); ++claw) {
            unsigned kc = rv.kc.claw_to_kc[claw];
            uniform(claw) = 1.0 / double(rv.kc.kc_to_claws[kc].size());
        }
    }
    return uniform;
}

/* Sets the w*_unscaled APL weight vectors. Called at the start of fit_sparseness.
 * APL weights are always these vectors times the corresponding scalar (e.g. wAPLKC =
 * wAPLKC_scale * wAPLKC_unscaled), and tuning only changes the scalars (see
 * add_to_apl_weight_scales), so this (along with those scalars) defines all APL
 * weight normalization.
 *
 * Preset vectors (p.kc.preset_w[APLKC|KCAPL] / p.pn.preset_w[APLPN|PNAPL]) are each
 * multiplied by one positive factor (if p.kc.normalize_apl_weights=true), so that:
 * - one-row-per-KC wAPLKC / wKCAPL have a mean of 1 across KCs.
 * - one-row-per-claw wAPLKC / wKCAPL have a mean of 1 across claws (so each KC's total,
 *   summed over its claws, has a mean of #claws/#KCs across KCs). If
 *   p.kc.apl_weights_kc_mean=true, they are instead scaled so these per-KC totals have
 *   a mean of 1.
 * - wAPLPN / wPNAPL (one entry per bouton) have a mean of 1 across boutons.
 * Entries that are 0 (e.g. claws without any APL synapses) count towards these means,
 * and stay 0. Nothing is normalized within each KC (or glomerulus/PN), so a KC with more
 * (or stronger) claws, or a glomerulus with more boutons, keeps proportionally more
 * total weight.
 *
 * Non-preset KC<>APL weights are uniform if tuned (each KC's total weight is 1, split
 * evenly across its claws), or used as set in rv.kc.w[APLKC|KCAPL] if not tuned (with
 * their scales set to 1).
 *
 * Each vector is then multiplied by its p.[kc|pn].w*_pretune_scale. */
void init_apl_weights(ModelParams const& p, RunVars& rv) {
    auto init_kc_apl_weights = [&](Matrix const& w, bool preset, double& scale) {
        if (preset) {
            if (!p.kc.normalize_apl_weights) {
                return w;
            }
            // same as w.size() if not wPNKC_one_row_per_claw
            double target_sum = p.kc.apl_weights_kc_mean ? double(p.kc.N) : w.size();
            return normalized_apl_weights(w, target_sum);
        }
        if (p.kc.tune_apl_weights) {
            return uniform_kc_apl_weights(p, rv, w);
        }
        scale = 1.0;
        return w;
    };
    rv.kc.wAPLKC_unscaled = p.kc.wAPLKC_pretune_scale * init_kc_apl_weights(
        rv.kc.wAPLKC, p.kc.preset_wAPLKC, rv.kc.wAPLKC_scale
    );
    rv.kc.wKCAPL_unscaled = p.kc.wKCAPL_pretune_scale * init_kc_apl_weights(
        rv.kc.wKCAPL, p.kc.preset_wKCAPL, rv.kc.wKCAPL_scale
    );

    auto init_pn_apl_weights = [&](Matrix const& w) {
        if (!p.kc.normalize_apl_weights) {
            return w;
        }
        return normalized_apl_weights(w, w.size());
    };
    if (p.pn.preset_wAPLPN) {
        rv.pn.wAPLPN_unscaled = p.pn.wAPLPN_pretune_scale * init_pn_apl_weights(
            rv.pn.wAPLPN
        );
    }
    if (p.pn.preset_wPNAPL) {
        rv.pn.wPNAPL_unscaled = p.pn.wPNAPL_pretune_scale * init_pn_apl_weights(
            rv.pn.wPNAPL
        );
    }
}

/* Adds `delta` to wAPLKC_scale and wAPLPN_scale, and `delta` divided by #KCs (even if
 * wPNKC_one_row_per_claw=true) and #boutons to wKCAPL_scale and wPNAPL_scale,
 * respectively. Tuning starts all scales at 0, and only changes them through this, so
 * they are effectively one tuned parameter, with:
 *   wAPLPN_scale = wAPLKC_scale
 *   wKCAPL_scale = wAPLKC_scale / #KCs
 *   wPNAPL_scale = wAPLKC_scale / #boutons
 * With the normalization in init_apl_weights, the KC->APL input is then wAPLKC_scale
 * times the mean (across KCs) of each KC's activity times its total weight (and
 * similarly for bouton->APL input, with the mean across boutons). */
void add_to_apl_weight_scales(ModelParams const& p, RunVars& rv, double delta) {
    rv.kc.wAPLKC_scale += delta;
    rv.kc.wKCAPL_scale += delta / double(p.kc.N);
    if (p.pn.preset_wAPLPN) {
        rv.pn.wAPLPN_scale += delta;
    }
    if (p.pn.preset_wPNAPL) {
        rv.pn.wPNAPL_scale += delta / double(p.pn.n_total_boutons);
    }
}

/* Sets each APL weight vector to its scale times its w*_unscaled vector. */
void apply_apl_weight_scales(ModelParams const& p, RunVars& rv) {
    rv.kc.wAPLKC = rv.kc.wAPLKC_scale * rv.kc.wAPLKC_unscaled;
    rv.kc.wKCAPL = rv.kc.wKCAPL_scale * rv.kc.wKCAPL_unscaled;
    if (p.pn.preset_wAPLPN) {
        rv.pn.wAPLPN = rv.pn.wAPLPN_scale * rv.pn.wAPLPN_unscaled;
    }
    if (p.pn.preset_wPNAPL) {
        rv.pn.wPNAPL = rv.pn.wPNAPL_scale * rv.pn.wPNAPL_unscaled;
    }
}

// NOTE: if called within a parallel region, must be inside an `OmpExceptionCapture::run`
// body, or the process aborts.
void sparsity_nonconvergence_failure(ModelParams const&p, RunVars const& rv) {
    std::string msg = cat("did not get within tolerance of p.kc.sp_target within "
        "p.kc.max_iters=", p.kc.max_iters, " iterations! failure! (thr_tuning_iters=",
        rv.kc.thr_tuning_iters, " tuning_iters=", rv.kc.tuning_iters, ")"
    );
    rv.log(msg);
    throw std::invalid_argument(msg);
}

/* Most recent values of wAPLKC_scale (already simulated) that produced sparsity above
 * (too_low) and below (too_high) target, used for binary search when
 * p.kc.binary_search_on_overshoot=true. 0 if no such scale yet. */
struct WAPLKCScaleBracket {
    double too_low_wAPLKC_scale = 0.0;
    double too_high_wAPLKC_scale = 0.0;

    bool found() const {
        return too_low_wAPLKC_scale != 0 && too_high_wAPLKC_scale != 0;
    }
};

/* Should only be called with sparsity actually simulated at current wAPLKC_scale. */
void update_wAPLKC_scale_bracket(ModelParams const& p, RunVars const& rv, double sp,
    WAPLKCScaleBracket& bracket) {

    if (sp < p.kc.sp_target) {
        bracket.too_high_wAPLKC_scale = rv.kc.wAPLKC_scale;
    } else if (sp > p.kc.sp_target) {
        bracket.too_low_wAPLKC_scale = rv.kc.wAPLKC_scale;
    }
}

// TODO refactor to share some of this w/ threshold tuning logic? easy to share
// much of it? esp if i also need backoff logic in thr tuning case, would be nice to
// share here.
void scale_APL_weights(ModelParams const& p, RunVars& rv, double sp,
    WAPLKCScaleBracket const& bracket) {

    double lr;
    double delta;
    double rel_sp_diff = (sp - p.kc.sp_target) / p.kc.sp_target;
    bool binary_searching = p.kc.binary_search_on_overshoot && bracket.found();

    while (true) {
        if (binary_searching) {
            // bracket bounds are only updated (in fit_sparseness) after the sparsity
            // at this midpoint is simulated
            double midpoint = (
                (bracket.too_low_wAPLKC_scale + bracket.too_high_wAPLKC_scale) / 2
            );
            delta = midpoint - rv.kc.wAPLKC_scale;
            if (rv.verbose) {
                rv.log(cat("binary searching between too_low_wAPLKC_scale=",
                    bracket.too_low_wAPLKC_scale, " and too_high_wAPLKC_scale=",
                    bracket.too_high_wAPLKC_scale
                ));
            }
        } else {
            /* Modify the APL<->KC weights in order to move in the
             * direction of the target sparsity. */
            if (!p.kc.linear_lr_falloff) {
                lr = p.kc.sp_lr_coeff / sqrt(double(rv.kc.tuning_iters + 1.0));
            } else {
                lr = p.kc.sp_lr_coeff / double(rv.kc.tuning_iters + 1.0);
            }
            // do need to calculate this way, rather than using rel_sp_diff like:
            // delta = rel_sp_diff * lr;
            // ...just to preserve exact numerical behavior for previous outputs.
            // probably not otherwise important. could also compare against wAPLKC in
            // old outputs w/ np.isclose/similar.
            delta = (sp - p.kc.sp_target) * lr / p.kc.sp_target;
        }

        // all scales are kept in fixed ratios (see add_to_apl_weight_scales), so all
        // are positive if this one is
        if (rv.kc.wAPLKC_scale + delta > 0) {
            break;
        }

        // midpoint between two (positive) scales already used should be positive,
        // and decreasing step size via tuning_iters would not change it anyway
        check(!binary_searching);

        rv.kc.tuning_iters++;
        // >= because tuning_iters will also be incremented once this step is done
        if (rv.kc.tuning_iters >= p.kc.max_iters) {
            // will exit with err
            sparsity_nonconvergence_failure(p, rv);
        }
        // TODO just immediately start at what we need? or change calc to
        // not have the issue where it can give a delta that would bring wAPLKC
        // [/whatever] below 0?
        rv.log(cat("incrementing tuning_iters=", rv.kc.tuning_iters,
            " to get lower step size (to keep wAPLKC_scale positive)"
        ));
    }
    // TODO warn (or do something to prevent) delta from being too large
    // of a percentage of the value? that seems to be main reason we have to redo
    // the scales (or tweak the learning rates), b/c of the oscillations and long
    // time to get back to right range after almost setting a param to 0
    // TODO store biggest percentage of value we subtracted? store how many times we
    // had to back off?
    // TODO store whether we ever overshot? how many times?

    // TODO still log at least some of this unconditionally? go back to having
    // it all unconditional?
    rv.log(cat("i=", rv.kc.tuning_iters, " sp=", sp, " target=", p.kc.sp_target,
        " rel_sp_diff=", rel_sp_diff, " acc=", p.kc.sp_acc,
        " wAPLKC_scale=", rv.kc.wAPLKC_scale, " delta(wAPLKC)=", delta,
        binary_searching ? std::string(" (binary search)") : cat(" lr=", lr)
    ));

    add_to_apl_weight_scales(p, rv, delta);
    check(rv.kc.wKCAPL_scale > 0);
    if (p.pn.preset_wAPLPN) {
        check(rv.pn.wAPLPN_scale > 0);
    }
    if (p.pn.preset_wPNAPL) {
        check(rv.pn.wPNAPL_scale > 0);
    }
    apply_apl_weight_scales(p, rv);

    // TODO put behind verbose flag
    rv.log("at end of scale_APL_weights:");
    log_apl_weights(p, rv);

    rv.kc.tuning_iters++;
}


Matrix n_spikes_to_responses(ModelParams const& p, RunVars& rv, Matrix const&
    n_spikes_per_kc_and_odor) {
    check(p.kc.N == n_spikes_per_kc_and_odor.rows());
    // should be of shape (# KCs, [either # odors, or 1 when called from run_KC_sims])
    Matrix responses = Eigen::MatrixXd::Zero(
        n_spikes_per_kc_and_odor.rows(), n_spikes_per_kc_and_odor.cols()
    );
    // (delete) why not just 0.0 in 2nd arg to select? causes compilation error
    // regarding type inference:
    // libolfsysm/src/olfsysm.cpp:1560:22: note:   mismatched types ‘const Eigen::DenseBase<Derived>’ and ‘double’
    responses = (
        n_spikes_per_kc_and_odor.array() > (p.kc.n_spikes_for_response - 1)
    ).select(1.0, responses);
    return responses;
}


double get_unique_fixed_thr(RunVars const& rv) {
    // NOTE: assuming p.kc.use_homeostatic_thrs=false (would need to pass ModelParams to
    // check here)

    // TODO why error w/ .array() on spont_in here, but it's used in
    // calc elsewhere (presumably out of necessity)?
    Column fixed_thr = rv.kc.thr - rv.kc.spont_in*2.0;
    double fixed_thr_max = fixed_thr.maxCoeff();
    double fixed_thr_min = fixed_thr.minCoeff();
    check(abs(fixed_thr_max - fixed_thr_min) < 1e-6);
    return fixed_thr_min;
}


void update_thr_offset(ModelParams const& p, RunVars& rv, double sp) {
    double pre_apl_target = pre_apl_sp_target(p);
    /* Modify the APL<->KC weights in order to move in the
     * direction of the target sparsity. */
    double lr = p.kc.thr_sp_lr_coeff / sqrt(double(rv.kc.thr_tuning_iters + 1));
    // do need to calculate this way, rather than using rel_sp_diff like:
    // delta = rel_sp_diff * lr;
    // ...just to preserve exact numerical behavior for previous outputs. probably
    // not otherwise important. could also compare against thr in old outputs w/
    // np.isclose/similar.
    double delta = (sp - pre_apl_target) * lr / pre_apl_target;
    double rel_sp_diff = (sp - pre_apl_target) / pre_apl_target;

    rv.kc.thr.array() += delta;

    rv.log(cat("i=", rv.kc.thr_tuning_iters, " sp=", sp,
        " target=", pre_apl_target, " rel_sp_diff=", rel_sp_diff,
        " acc=", p.kc.thr_sp_acc, " delta(thr)=", delta, " lr=", lr,
        " thr.mean()=", rv.kc.thr.mean()
    ));

    int n_thr_lte0 = (rv.kc.thr.array() <= 0.0).count();
    // TODO also warn in python (esp at end)?
    if (n_thr_lte0 > 0) {
        rv.log(cat("WARNING: ", n_thr_lte0, " KCs with threshold <= 0!"));
    }

    // TODO re-order (wrt code above/below)? test case that actually should take max
    // # iters (or set it to 0/1?) (should this be at top of fn?)
    if (rv.kc.thr_tuning_iters > p.kc.max_iters) {
        // will exit with err
        sparsity_nonconvergence_failure(p, rv);
    }
}


void fit_sparseness(ModelParams const& p, RunVars& rv) {
    rv.log("fitting sparseness");

    std::vector<unsigned> tlist = p.kc.tune_from;
    if (!tlist.size()) {
        for (unsigned i = 0; i < get_nodors(p); i++) tlist.push_back(i);
    }

    // TODO only setZero and do initial sim_KC_layer calls if thr not set
    // (add another flag if i can't easily test if thr is set?)
    // (delete? actually currently doing those calls in any cases i don't want to be?)

    // TODO move all these log calls after we restore from setZero (and print
    // scales at same point, all using log_apl_weights(...))? (prob still want one up
    // here to debug, at least for now?)
    if (p.kc.preset_wAPLKC) {
        rv.log("fit_sparseness input APL weights (before normalization):");
        log_apl_weights(p, rv);
    }
    init_apl_weights(p, rv);

    if (p.kc.use_kc_kc_inh) {
        check_kc_kc_inh(p, rv);
    }
    if (p.kc.use_mbc1) {
        check_mbc1(p, rv);
    }
    // (as in run_KC_sims, since fit_sparseness can also be called directly)
    check_ext_inh(p, rv);
    check_kc_spiking(p);
    check_apl_curve(p);

    // TODO check weights up here too in any cases? just preset_*? checked below in
    // what should be all cases, but only after a bit of monkeying w/ weights
    // TODO (delete? restore?) what was causing negative wAPLKC weights here in wd20
    // case? (not sure i can repro anymore)
    // TODO do regardless of tune_apl_weights here? (prob not initialized correctly here
    // in anything but the preset_*=true cases tho? at least not on first call?)
    //if (!p.kc.tune_apl_weights) {
    //    check_weights(p, rv);
    //}

    /* Calculate spontaneous input to KCs. */
    Column pn_spont = sample_PN_spont(p, rv);

    check(pn_spont.cols() == 1);
    check(pn_spont.rows() > 1);
    check(!pn_spont.hasNaN());
    // TODO why was this multiplication not throwing some error? (when wPNKC had #
    // boutons for cols, and pn_spont was a vector (col/row?) of length # gloms
    // (gave output that was a vector of length # KCs still, i believe? just not all
    // initialized correctly?)
    Column spont_in_ini;
    if (p.pn.bouton_ves_p > 0) {
        // (as in run_KC_sims, since fit_sparseness can also be called directly)
        check(p.pn.n_total_boutons > 0);
        check(p.pn.bouton_tau_r > 0);
        // same transfer as in sim_KC_layer, with each bouton's pool at its steady state
        // for its spontaneous rate (as each odor simulation starts with)
        spont_in_ini = rv.kc.wPNKC * pn_spont.cwiseProduct(
            bouton_pool_steady_state(p, pn_spont)
        );
    } else {
        spont_in_ini = rv.kc.wPNKC * pn_spont;
    }
    // TODO delete after debugging?
    check(!spont_in_ini.hasNaN());
    Column spont_in;
    // if `n_claws_active_to_spike > 0`, spont_in should be of length equal to # claws
    // (as spont_in_ini should be here)
    if (p.kc.wPNKC_one_row_per_claw && p.kc.n_claws_active_to_spike <= 0) {
        // TODO delete
        rv.log("setting spont_in w/ sum_across...");
        //
        // TODO TODO or do i actually want/need separate spont input for each bouton
        // (for some ways of running that code? for test_btn_expansion to pass?)
        // TODO TODO add python test checking this is doing what i want? is it just
        // (if anything) the other use of this causing issues (in sim_KC_layer)? only in
        // bouton case too maybe? (bouton + claw case seems OK actually. that's covered
        // in python test_dynamics_indexing now)
        spont_in = sum_across_claws_within_each_kc(p, rv,
            saturate_claws(p, spont_in_ini)
        );
    } else {
        // TODO delete
        rv.log("setting spont_in to spont_in_ini...");
        //
        spont_in = spont_in_ini;
        if (p.kc.n_claws_active_to_spike > 0) {
            check(spont_in.size() == rv.kc.nclaws_total);
        }
    }
    // TODO sanity check spont_in here? initialize w/ some sentinel (NAN?) and
    // check we have no more of that? seems set incorrectly now
    if (p.kc.n_claws_active_to_spike <= 0) {
        check(spont_in.size() == p.kc.N);
        // TODO factor into generic column checking (/ change of types)?
        check(spont_in.cols() == 1);
    }
    rv.kc.spont_in = spont_in;

    // TODO delete after debugging? do for orn_deltas input too, if don't already have?
    check(!spont_in.hasNaN());

    double initial_fixed_thr_offset = 0;

    if (!p.kc.use_vector_thr) {
        if (!p.kc.use_fixed_thr) {
            /* Set starting values for the things we'll tune. */
            // TODO test i'm able to restore these properly in non-preset cases too
            // TODO only zero these if tune_apl_weights?
            rv.kc.wAPLKC.setZero();
            rv.kc.wKCAPL.setZero();
            // TODO TODO maybe i actually don't want PN<>APL ones 0 for threshold
            // selection? defeat whole purpose? (prob not)
            if (p.pn.preset_wAPLPN) {
                rv.pn.wAPLPN.setZero();
            }
            if (p.pn.preset_wPNAPL) {
                rv.pn.wPNAPL.setZero();
            }

            rv.log("setting threshold higher than should ever be "
                "reached, to disable KC spiking for threshold-setting phase"
            );
            // Higher than will ever be reached. I believe this is so the KCs don't have
            // their Vm reset at arbitrary points when we are trying to pick the
            // thresholds. Also has consequence of disabling APL, at least for main path
            // where it depends on KC spiking (will want to manually [temporarily] zero
            // APL weights to achieve same effect for code path where APL activity does
            // not depend on KC spiking)
            rv.kc.thr.setConstant(1e5);
        }
        else {
            rv.log(cat("using FIXED threshold: ", p.kc.fixed_thr));
            // TODO would it ever make sense to have add_fixed_thr_to_spont=False?
            // when? in any cases i use? doc (only seem to set it False in mb_model.py
            // when using homeostatic thresholds, and i could move that logic in here)
            if (p.kc.add_fixed_thr_to_spont) {
                // TODO TODO why again the *2? doc!
                rv.log("adding fixed threshold to 2 * spontaneous PN input");
                // TODO what are units of spont_in? doc these as units of fixed_thr
                rv.kc.thr = p.kc.fixed_thr + spont_in.array()*2.0;
            } else {
                rv.kc.thr.setConstant(p.kc.fixed_thr);
            }
        }
    // TODO is this code still used?
    } else {
        rv.log("using prespecified vector thresholds");
        // TODO even want to allow `add_fixed_thr_to_spont = False`? don't think it's
        // useful now
        if (p.kc.add_fixed_thr_to_spont) {
            rv.log("adding threshold to 2 * spontaneous PN input");
            // do i need .array() here? yes, need LHS .array() to avoid err, at least w/
            // RHS as it is here
            rv.kc.thr.array() += spont_in.array()*2.0;
        }
    }

    // TODO or should i use std::numeric_limits<double>::quiet_NaN() from C++ <limits>?
    // this is C NaN from <math.h>
    // TODO why does this not seem to be doing anything? log right after?
    // (or at least, by the time we call `...pks = KCpks`, no NaN remain. not surprising
    // really...)
    // TODO delete? was mainly for debugging
    rv.kc.pks.setConstant(NAN);

    /* Used for measuring KC voltage; defined here to make it shared across all
     * threads.*/
    // TODO TODO use tlist.size() instead of get_nodors for pks too? or get_nodors for
    // both? (somewhat recently added size def of pks in initializer up top, w/
    // get_nodors. could prob remove, and set size of that here)
    Matrix KCpks(p.kc.N, tlist.size());
    KCpks.setZero();

    /* Used to store odor response data during APL tuning. */
    Matrix KCmean_st(p.kc.N, 1+ ((tlist.size() - 1) / p.kc.apltune_subsample));

    bool sparsity_not_converged = true;
    bool under_max_iters = true;

    /* Used to store the current sparsity.
     * Initially set to the below value because, given default model
     * parameters, it causes tuning to complete in just one iteration. */
    double sp;
    if (p.kc.hardcode_initial_sp) {
        // NOTE: currently need to keep this initial value as-is, in order to reproduce
        // (at least) the hemibrain paper responses exactly (tests to reproduce those,
        // and some other outputs, currently set hardcode_initial_sp=True).
        sp = 0.0789;
        rv.log(cat("pretending initial sparsity is ", sp, ", rather than calculating "
            "it, because p.kc.hardcode_initial_sp=true. may be necessary to reproduce"
            " certain outputs exactly."
        ));
    }
    double initial_rel_sp_diff = 0;
    // if params were ever truly tuned independently, and not all linked to wAPLKC
    // scale, would need to expand on handling this provides
    double initial_wAPLKC_scale = 0;

    // local to this call, so bounds from any previous tuning (e.g. with different
    // thresholds) are not reused
    WAPLKCScaleBracket bracket;

    /* Used to count number of times looped; the 'learning rate' is decreased
     * as 1/sqrt(count) with each iteration. */
    rv.kc.tuning_iters = 0;
    rv.kc.thr_tuning_iters = 0;

    // TODO delete these and just always check against strs? why have these?
    unsigned const TTFIXED = 1;
    unsigned const TTHSTATIC = 2;
    unsigned const TTMIXED = 3;
    unsigned const TTUNIFORM = 4;
    unsigned const TTINVALID = 5;
    std::string tt = p.kc.thr_type;
    bool nott = (tt == "");
    unsigned thrtype =
        nott ?
            p.kc.use_fixed_thr ? TTFIXED :
            p.kc.use_homeostatic_thrs ? TTHSTATIC :
            TTUNIFORM
        :   tt == "uniform" ? TTUNIFORM :
            tt == "hstatic" ? TTHSTATIC :
            tt == "mixed" ? TTMIXED :
            tt == "fixed" ? TTFIXED :
            TTINVALID;
    if (thrtype == TTINVALID) {
        throw std::invalid_argument(cat("invalid p.kc.thr_type: ", tt));
    }

    // exceptions thrown inside the parallel region are rethrown after it
    OmpExceptionCapture exc;

    /* Break up into threads. */
#pragma omp parallel
    {
        // TODO is it necessary to define these matrices after the OMP parallel
        // statement? why? what would be different if they were defined above? is this
        // not potentially allocating memory per thread (just perhaps not b/c of eigen's
        // features)?
        /* Output matrices for the KC simulation. */
        Matrix Vm(p.kc.N, p.time.steps_all());
        Matrix spikes(p.kc.N, p.time.steps_all());
        Matrix nves(p.kc.N, p.time.steps_all());
        // one row per APL unit (if p.kc.n_apl_units > 1)
        Matrix inh(p.kc.n_apl_units, p.time.steps_all());
        Matrix Is(p.kc.n_apl_units, p.time.steps_all());
        Matrix Is_from_kcs(1, p.time.steps_all());
        Matrix Is_from_pns(1, p.time.steps_all());
        // NOTE: rv.kc.nclaws_total currently initialized at start of run_KC_sims, right
        // before fit_sparseness call
        Matrix claw_sims(rv.kc.nclaws_total, p.time.steps_all());

        Matrix bouton_sims(p.pn.n_total_boutons, p.time.steps_all());

        // TODO did adding use_fixed_thr here break anything?
        if (thrtype != TTFIXED && !(p.kc.use_vector_thr || p.kc.use_fixed_thr)) {
#pragma omp single
            exc.run([&] {
                rv.log(cat("choosing thresholds from spontaneous input (thrtype=",
                   thrtype, " [=", p.kc.thr_type, "])"
                ));
                // TODO problem that these checks are no longer running in
                // (some? any?) use_fixed_thr=true cases?
                check(rv.kc.wAPLKC.isZero());
                check(rv.kc.wKCAPL.isZero());
                if (p.pn.preset_wAPLPN) {
                    check(rv.pn.wAPLPN.isZero());
                }
                if (p.pn.preset_wPNAPL) {
                    check(rv.pn.wPNAPL.isZero());
                }
            });

            // TODO maybe i still want to sim_KC_layer in use_vector_thr case
            // (just not use it to pick a thr)?

            /* Measure voltages achieved by the KCs, and choose a threshold
             * based on that. */
#pragma omp for
            for (unsigned i=0; i<tlist.size(); i++) {
                exc.run([&] {
                    sim_KC_layer(p, rv, rv.pn.sims[tlist[i]], rv.ffapl.vm_sims[tlist[i]],
                        Vm, spikes, nves, inh, Is, claw_sims, bouton_sims,
                        Is_from_kcs, Is_from_pns, tlist[i]
                    );
                    // TODO (probably at end of sim_KC_layer), check all quantities are
                    // fully initialized? maybe init w/ NaN or something (instead of 0,
                    // where easily possible), to make that check easier?
                    check(inh.isZero());
                    check(Is.isZero());
                    // TODO also do on Is_from_[kcs|pns]?
#pragma omp critical
                    // TODO TODO why subtracting 2x spont_in first? just cancel out what
                    // similar offset in threshold choosing fns? doc (+ make sure
                    // per-claw threshold case handled correctly too)
                    KCpks.col(i) = Vm.rowwise().maxCoeff() - spont_in*2.0;
                });
            }

#pragma omp single
            exc.run([&] {
                rv.kc.pks = KCpks;

                /* Finish picking thresholds. */
                rv.kc.thr =
                    (thrtype == TTHSTATIC ? choose_KC_thresh_homeostatic :
                     thrtype == TTMIXED ? choose_KC_thresh_mixed :
                     choose_KC_thresh_uniform)
                    (p, KCpks, spont_in);

                if (rv.verbose) {
                    // TODO also log in fixed thr case (in uniform way?)?
                    log_stats(rv, rv.kc.thr, "thr");
                    // TODO only log this if thr_type is s.t. it's relative to spont?
                    // (ever going to use other thr_type's again though?)
                    log_stats(rv, spont_in, "spont_in");
                }

                // can not reduce down to a single values in homeostatic_thrs case,
                // because then there is a separate threshold for each KC (and not all
                // at same offset with respect to spont_in either)
                if (!p.kc.use_homeostatic_thrs) {
                    // if `n_spikes_for_response > 1`, this is used as a starting point
                    // to find a (lower) threshold that has the (pre-APL) target
                    // fraction responding at the higher # of spikes
                    initial_fixed_thr_offset = get_unique_fixed_thr(rv);
                    check(initial_fixed_thr_offset >= 0);
                    rv.log(cat("fixed_thr: ", initial_fixed_thr_offset));
                } else {
                    check(p.kc.n_spikes_for_response == 1);
                }
            });

            if (p.kc.n_spikes_for_response > 1) {
#pragma omp single
                exc.run([&] {
                    // redundant w/ check in `else` above, but just to be clear
                    check(!p.kc.use_homeostatic_thrs);

                    rv.log(cat("tuning threshold to get (pre-APL) target sparsity ",
                        "where n_spikes_for_response=", p.kc.n_spikes_for_response
                    ));
                });
                /* Continue tuning until we reach the threshold that provides the
                 * desired (no-APL) sparsity, for a given number of spikes required to
                 * be considered a response. */
                do {
#pragma omp barrier

                /* Run through a bunch of odors to test sparsity. */
#pragma omp for
                    // TODO either rename this *subsample param (preferable, prob),
                    // define another, or always use all odors (here and in all cases?
                    // probably don't always want that on hallem...)
                    for (unsigned i=0; i<tlist.size(); i+=p.kc.apltune_subsample) {
                        exc.run([&] {
                            sim_KC_layer(p, rv, rv.pn.sims[tlist[i]],
                                rv.ffapl.vm_sims[tlist[i]], Vm, spikes, nves, inh, Is,
                                claw_sims, bouton_sims, Is_from_kcs, Is_from_pns,
                                tlist[i]
                            );
                            KCmean_st.col(i / p.kc.apltune_subsample) =
                                spikes.rowwise().sum();
                        });
                    }
#pragma omp single
                    exc.run([&] {
                        KCmean_st = n_spikes_to_responses(p, rv, KCmean_st);
                        sp = KCmean_st.mean();
                        sparsity_not_converged = (
                            abs(sp - pre_apl_sp_target(p)) >
                            (p.kc.thr_sp_acc * pre_apl_sp_target(p))
                        );
                        under_max_iters = rv.kc.thr_tuning_iters <= p.kc.max_iters;

                        if (rv.kc.thr_tuning_iters == 0) {
                            initial_rel_sp_diff = (
                                (sp - pre_apl_sp_target(p)) / pre_apl_sp_target(p)
                            );
                        }
                        if (sparsity_not_converged) {
                            update_thr_offset(p, rv, sp);
                            rv.kc.thr_tuning_iters++;
                        }
                    });
                // TODO define separate max_iters for this?
                // (the `omp single` above ends with a barrier, so all threads see the
                // same `exc.failed()`)
                } while (sparsity_not_converged && under_max_iters && !exc.failed());
#pragma omp barrier
#pragma omp single
                exc.run([&] {
                    rv.kc.thr_tuning_iters--;
                    rv.log(cat("done tuning threshold for n_spikes_for_response=",
                        p.kc.n_spikes_for_response
                    ));
                    rv.log(cat("rv.kc.thr.mean()=", rv.kc.thr.mean(), " sp=", sp));

                    if (!under_max_iters) {
                        // this is just a hack to ensure we also failure in call below,
                        // consistent w/ call above (only need b/c the x-- above that
                        // i'm not currently sure if i can remove)
                        rv.kc.thr_tuning_iters++;
                        sparsity_nonconvergence_failure(p, rv);
                    }

                    check(initial_fixed_thr_offset != 0);

                    double tuned_fixed_thr_offset = get_unique_fixed_thr(rv);
                    double thr_delta_from_initial = (
                        initial_fixed_thr_offset - tuned_fixed_thr_offset
                    );
                    double lr_to_tune_in_one_iter;
                    if (thr_delta_from_initial != 0) {
                        lr_to_tune_in_one_iter = abs(
                            thr_delta_from_initial / initial_rel_sp_diff
                        );
                    } else {
                        lr_to_tune_in_one_iter = p.kc.thr_sp_lr_coeff;
                    }
                    rv.kc.thr_sp_lr_coeff_to_tune_in_one_iter = lr_to_tune_in_one_iter;
                    rv.log(cat("thr_sp_lr_coeff to tune in one step: ",
                        lr_to_tune_in_one_iter
                    ));
                });
            // TODO TODO err here if thr_tuning_iters == [thr_]max_iters! doesn't
            // currently! (need to test that is still true, not that my one test is
            // currently converging before max iters)
            // (or make sure loop above is, which is probably isn't)
            }
        }

        // TODO if i move the stuff in this `#pragma omp single` block up enough, can i
        // avoid need to switch back to single threaded? (without it here,
        // `use_connectome_APL_weights=True` sensitivity analysis check repro-ing output
        // w/ fixed wAPLKC/wKCAPL is failing, b/c crazy high values on output
        // wAPLKC/etc)
#pragma omp single
    // TODO combine this block into below (two adjacent #pragma single blocks...)?
    exc.run([&] {
        if (!p.kc.tune_apl_weights) {
            // (also restoring weights from any zeroing for threshold picking above)
            apply_apl_weight_scales(p, rv);
            rv.log("fit_sparseness FIXED APL weights:");
            log_apl_weights(p, rv);
            check_weights(p, rv);
        }
    });
        // TODO any point having the two separate (adjacent) `#pragma omp single` blocks
        // here? combine all code into one? maybe if i actually want to return earlier
        // w/ fixed APL weight scales, do that between them? work?
        // (probably, since below single block is just start of the if, not the whole
        // thing?)
        //
        // there used to be a barrier directive between them, but probably just
        // important that was before first loop iteration below, as it still is.

        /* Enter this region only if APL use is enabled; if disabled, just exit
         * (at this point APL->KC weights are set to 0). */
        if (p.kc.tune_apl_weights) {
#pragma omp single
        exc.run([&] {
            // TODO delete? prints in scale_APL_weights replace this now?
            rv.log(cat("tuning APL<->KC weights; tuning begin (",
                        "target=", p.kc.sp_target,
                        " acc=", p.kc.sp_acc,
                        " sp_lr_coeff=", p.kc.sp_lr_coeff,
                        " thr=", rv.kc.thr.mean(),
                        ")"));

            rv.kc.tuning_iters = 0;

            /* Starting values for to-be-tuned APL weight scales. */
            rv.kc.wAPLKC_scale = 0;
            rv.kc.wKCAPL_scale = 0;
            rv.pn.wAPLPN_scale = 0;
            rv.pn.wPNAPL_scale = 0;
            // TODO TODO can i start at 1 instead?
            add_to_apl_weight_scales(p, rv, 2.0 * ceil(-log(p.kc.sp_target)));
            apply_apl_weight_scales(p, rv);

            rv.log("fit_sparseness INITIAL APL weights:");
            log_apl_weights(p, rv);
            check_weights(p, rv);
        });

        // instead of simulating initial weights, take first step from hardcoded sp
        if (p.kc.hardcode_initial_sp) {
#pragma omp single
            exc.run([&] {
                initial_rel_sp_diff = (sp - p.kc.sp_target) / p.kc.sp_target;
                initial_wAPLKC_scale = rv.kc.wAPLKC_scale;
                scale_APL_weights(p, rv, sp, bracket);
            });
        }

        /* Continue tuning until we reach the desired sparsity. */
        do {
#pragma omp barrier

            /* Run through a bunch of odors to test sparsity. */
#pragma omp for
            for (unsigned i=0; i<tlist.size(); i+=p.kc.apltune_subsample) {
                exc.run([&] {
                    sim_KC_layer(p, rv, rv.pn.sims[tlist[i]], rv.ffapl.vm_sims[tlist[i]],
                        Vm, spikes, nves, inh, Is, claw_sims, bouton_sims,
                        Is_from_kcs, Is_from_pns, tlist[i]
                    );
                    // TODO assert this is not true here? was it only because scale
                    // factor was negative here? expect above, but not here, right?
                    // (may still be some odors with no response at some point though...)
                    if (inh.isZero()) {
                        rv.log(cat(
                            "odor ", i, " had all 0 inh (presumably no response either)!"
                        ));
                    }
                    //
                    KCmean_st.col(i / p.kc.apltune_subsample) = spikes.rowwise().sum();
                });
            }

#pragma omp single
            exc.run([&] {
                KCmean_st = n_spikes_to_responses(p, rv, KCmean_st);
                sp = KCmean_st.mean();
                // TODO also log this relative diff, if actually any sign there is a
                // computation mismatch between here and python (is there tho?)
                // (already doing in scale_APL_weights?)
                sparsity_not_converged = (
                    abs(sp - p.kc.sp_target) > (p.kc.sp_acc * p.kc.sp_target)
                );
                // only reached w/ tuning_iters == 0 if hardcode_initial_sp=false
                if (rv.kc.tuning_iters == 0) {
                    initial_rel_sp_diff = (sp - p.kc.sp_target) / p.kc.sp_target;
                    initial_wAPLKC_scale = rv.kc.wAPLKC_scale;
                }
                if (p.kc.binary_search_on_overshoot) {
                    update_wAPLKC_scale_bracket(p, rv, sp, bracket);
                }
                // scale_APL_weights increments tuning_iters, so this allows at most
                // max_iters steps, each followed by a simulation to check sparsity
                under_max_iters = rv.kc.tuning_iters < p.kc.max_iters;
                if (sparsity_not_converged && under_max_iters) {
                    scale_APL_weights(p, rv, sp, bracket);
                }
            });
        } while (sparsity_not_converged && under_max_iters && !exc.failed());
#pragma omp barrier
    }}
    exc.rethrow();
    // TODO not an issue that (all) below is not in a `#pragma omp single`? might be...
    if (p.kc.tune_apl_weights) {
        if (sparsity_not_converged) {
            sparsity_nonconvergence_failure(p, rv);
        }

        // initial weights (hardcode_initial_sp=false) may already be within tolerance,
        // but still counting that as one iteration, so that tuning_iters >= 1 whenever
        // tuning happens (and still == 1 if tuning took one step)
        if (rv.kc.tuning_iters == 0) {
            rv.kc.tuning_iters = 1;
        }

        check(initial_rel_sp_diff != 0);
        check(initial_wAPLKC_scale != 0);

        double wAPLKC_delta_from_initial = initial_wAPLKC_scale - rv.kc.wAPLKC_scale;
        double lr_to_tune_in_one_iter;
        if (wAPLKC_delta_from_initial != 0) {
            lr_to_tune_in_one_iter = abs(
                wAPLKC_delta_from_initial / initial_rel_sp_diff
            );
        } else {
            lr_to_tune_in_one_iter = p.kc.sp_lr_coeff;
        }
        // TODO also assert matches any initial sp_lr_coeff, esp if different from
        // default sp_lr_coeff
        // TODO or set max_iters=1 when expecting to tune in one iter, to nip whatever
        // bug i have earlier?
        rv.kc.sp_lr_coeff_to_tune_in_one_iter = lr_to_tune_in_one_iter;

        // TODO TODO move sparsity non-convergence error to some error code here,
        // and catch in python (-> convert to something like
        // [APL]TuningConvergenceError) (or can i already catch ValueError in python
        // just fine, assuming i filter on message maybe?)
        // TODO why does it sometimes present (in python) as:
        // ```
        // did not get within tolerance of p.kc.sp_target within p.kc.max_iters=100
        // iterations! failure!
        // Traceback (most recent call last):
        //   File "./boost_apl_megamat_model_multiresponders.py", line 167, in <module>
        //
        //   File "./boost_apl_megamat_model_multiresponders.py", line 161, in main
        //     }
        //   File "./boost_apl_megamat_model_multiresponders.py", line 89, in
        //   run_tuned_and_multireponsder_apl_b
        // oosted
        //     pretune_apl_boost_kws['_wAPLKC'] = _wAPLKC
        //   File "/home/tom/src/al_analysis/al_analysis/mb_model.py", line 16634, in
        //   fit_and_plot_mb_model
        //     responses, spike_counts, wPNKC, param_dict = fit_mb_model(
        //   File "/home/tom/src/al_analysis/al_analysis/mb_model.py", line 13020, in
        //   fit_mb_model
        //     osm.run_KC_sims(mp, rv, True)
        // ValueError: libolfsysm/src/olfsysm.cpp:1248 in
        // `sparsity_nonconvergence_failure` check `rv.kc.tuning_
        // iters <= p.kc.max_iters` failed
        // ```
        // ...and sometimes like:
        // ```
        // terminate called after throwing an instance of 'std::invalid_argument'
        //  what():  libolfsysm/src/olfsysm.cpp:1248 in
        //  `sparsity_nonconvergence_failure` check `rv.kc.tuning_iters <=
        //  p.kc.max_iters` failed
        // Fatal Python error: Aborted
        //
        // Thread 0x00007f1a2aeff700 (most recent call first):
        //   File "/usr/lib/python3.8/threading.py", line 306 in wait
        //   File "/usr/lib/python3.8/threading.py", line 558 in wait
        //   File "/home/tom/src/al_analysis/venv/.../site-packages/tqdm/_monitor.py",
        //   line 60 in run
        //   File "/usr/lib/python3.8/threading.py", line 932 in _bootstrap_inner
        //   File "/usr/lib/python3.8/threading.py", line 890 in _bootstrap
        //
        // Thread 0x00007f1acea15740 (most recent call first):
        //   File "/home/tom/src/al_analysis/al_analysis/mb_model.py", line 13020 in
        //   fit_mb_model
        //   File "/home/tom/src/al_analysis/al_analysis/mb_model.py", line 16634 in
        //   fit_and_plot_mb_model
        //   File "./boost_apl_megamat_model_multiresponders.py", line 102 in
        //   run_tuned_and_multireponsder_apl_boosted
        //   File "./boost_apl_megamat_model_multiresponders.py", line 174 in main
        //   File "./boost_apl_megamat_model_multiresponders.py", line 180 in <module>
        // Aborted (core dumped)
        // ```
        // try to get them all to be ValueErrors that can be handled the same way in
        // python (or otherwise, more reason to use some other status code here, and
        // only raise an error in python)

        if (rv.verbose) {
            // TODO TODO calculate and print something like this on each iteration
            // of tuning? (for guessing, if we fail to converge initially)
            // TODO print even if verbose=False? getting a lot of other output less
            // important than this now...
            rv.log(cat("sp_lr_coeff to tune in one step: ", lr_to_tune_in_one_iter));
        }
    }

    // TODO delete this flag? if only going to use ready (and since this code is also
    // currently hit for fixed thr / APL weights case?)?
    rv.kc.tuning_successful = true;

    rv.ready = true;

    // TODO delete
    rv.log(cat("FINAL TUNING_ITERS=", rv.kc.tuning_iters));
    //

    // TODO different message (esp if will also be printed for fixed thr/apl cases?
    // or just delete?)
    rv.log("done fitting sparseness");
    if (rv.verbose) {
        rv.log();
    };
}

void sim_ORN_layer(ModelParams const& p, RunVars const& rv, int odorid, Matrix& orn_t) {
    /* Initialize with spontaneous activity. */
    orn_t = p.orn.data.spont*p.time.row_all();
    // TODO TODO can orn_t go negative? i think i'm seeing that in some outputs???
    // is that reasonable?
    // TODO inspect some timecourses where it goes negative?
    // TODO TODO see >=0 constraining line in sim_PN_layer (?)

    /* "Odor input to ORNs" (Kennedy comment)
     * Smoothed timeseries of spont...odor rate...spont */
    Matrix   odor = orn_t + p.orn.data.delta.col(odorid)*p.time.stim.row_all();
    smoothts_exp(odor, 0.02/p.time.dt); // where does 0.02 come from!?

    double mul = p.time.dt/p.orn.taum;
    for (unsigned t = 1; t < p.time.steps_all(); t++) {
        orn_t.col(t) = orn_t.col(t-1)*(1.0-mul) + odor.col(t)*mul;
    }
}

void sim_LN_layer(ModelParams const& p, Matrix const& orn_t, Row& inhA, Row& inhB) {
    Row potential(1, p.time.steps_all()); potential.setConstant(300.0);
    Row response(1, p.time.steps_all());  response.setOnes();
    inhA.setConstant(50.0);
    inhB.setConstant(50.0);
    double inh_LN = 0.0;

    double dinhAdt, dinhBdt, dLNdt;
    double scaling = double(get_ngloms(p)) / double(p.orn.n_physical_gloms);
    for (unsigned t = 1; t < p.time.steps_all(); t++) {
        dinhAdt = -inhA(t-1) + response(t-1);
        dinhBdt = -inhB(t-1) + response(t-1);
        dLNdt =
            -potential(t-1)
            // TODO add parens or otherwise make evaluation order of all the divisions
            // more clear (left-to-right i assume?)
            +pow(orn_t.col(t-1).mean()*scaling, 3.0) / scaling / 2.0*inh_LN;
        inhA(t) = inhA(t-1) + dinhAdt*p.time.dt/p.ln.tauGA;
        inhB(t) = inhB(t-1) + dinhBdt*p.time.dt/p.ln.tauGB;
        inh_LN = p.ln.inhsc/(p.ln.inhadd+inhA(t));
        potential(t) = potential(t-1) + dLNdt*p.time.dt/p.ln.taum;
        // TODO delete?
        //response(t) = potential(t) > lnp.thr ? potential(t)-lnp.thr : 0.0;
        response(t) = (potential(t)-p.ln.thr)*double(potential(t)>p.ln.thr);
    }
}
void sim_PN_layer(
    ModelParams const& p, RunVars& rv,
    Matrix const& orn_t, Row const& inhA, Row const& inhB,
    Matrix& pn_t) {
    // TODO verify this isn't actually making noise (both params 0? or sd at least?)?
    // It should be seed-able if it is.
    std::normal_distribution<double> noise(p.pn.noise.mean, p.pn.noise.sd);

    Column spont  = p.orn.data.spont*p.pn.inhsc/(p.orn.data.spont.sum()+p.pn.inhadd);
    pn_t          = p.orn.data.spont*p.time.row_all();
    double inh_PN = 0.0;

    Column orn_delta;
    Column dPNdt;
    for (unsigned t = 1; t < p.time.steps_all(); t++) {
        orn_delta = orn_t.col(t-1)-p.orn.data.spont;

        dPNdt = -pn_t.col(t-1) + spont;
        dPNdt +=
            200.0*((orn_delta.array()+p.pn.offset)*p.pn.tanhsc/200.0*inh_PN).matrix(
                ).unaryExpr<double(*)(double)>(&tanh);

        add_randomly([&noise](){return noise(g_randgen);}, dPNdt);

        inh_PN = p.pn.inhsc/(p.pn.inhadd+0.25*inhA(t)+0.75*inhB(t));
        pn_t.col(t) = pn_t.col(t-1) + dPNdt*p.time.dt/p.pn.taum;

        // TODO TODO why not do something like this in sim_ORN_layer case too?
        // ann also handle the 2 cases the same way?
        pn_t.col(t) = (0.0 < pn_t.col(t).array()).select(pn_t.col(t), 0.0);
    }
}

/* PN rates given directly (rv.pn.preset_rates; see there). */

/* Tolerance (Hz) on the odor-evoked rates in rv.pn.preset_rates: an entry within this of
 * the model's own rate keeps the model's trace, and the trace of any other set entry has
 * the entry's rate to within this. */
double const PN_PRESET_RATE_TOL = 1e-9;

/* Largest shift (Hz) of a glomerulus's ORN drive apply_pn_preset_rates searches, and the
 * shift at which pn_rate_bounds reads the bounds (sim_PN_layer's tanh is +-1 there, in
 * double precision, from the first step after odor onset). */
double const PN_PRESET_SHIFT_MAX = 1e12;

/* Whether rv.pn.preset_rates is in use (i.e. the matrix is not empty). */
bool use_pn_preset_rates(RunVars const& rv) {
    return rv.pn.preset_rates.rows() > 0 || rv.pn.preset_rates.cols() > 0;
}

/* The steps of the PN rate reading (pn_evoked_rate) are inside the simulation. */
void check_pn_rate_windows(ModelParams const& p) {
    check(p.time.start_step() < p.time.stim.start_step());
    check(p.time.stim.start_step() < p.time.stim.end_step());
    check(p.time.stim.end_step() <= p.time.steps_all());
}

void check_pn_preset_rates(ModelParams const& p, RunVars const& rv) {
    if (!use_pn_preset_rates(rv)) {
        return;
    }
    Matrix const& r = rv.pn.preset_rates;
    check(r.rows() == Eigen::Index(get_ngloms(p)));
    check(r.cols() == Eigen::Index(get_nodors(p)));
    bool no_inf = true;
    for (Eigen::Index j = 0; j < r.cols(); j++) {
        for (Eigen::Index i = 0; i < r.rows(); i++) {
            // (NaN entries keep the model's PN; every other entry must be finite)
            no_inf = no_inf && !std::isinf(r(i, j));
        }
    }
    check(no_inf);
    // (the rate of a noisy trace would be random)
    check(p.pn.noise.sd == 0.0);
    check_pn_rate_windows(p);
}

/* Mean of row `row` of `m` over columns [a, b), summed in order (one reading for every
 * caller, so the same trace always gives the same mean). */
double row_window_mean(Matrix const& m, Eigen::Index row, unsigned a, unsigned b) {
    double sum = 0.0;
    for (unsigned t = a; t < b; t++) {
        sum += m(row, t);
    }
    return sum / double(b - a);
}

/* The odor-evoked rate of row `row` of PN traces `pn_t` (# rows x
 * p.time.steps_all()): its mean over the steps the odor is on
 * (p.time.stim.start_step() to p.time.stim.end_step(), exclusive) minus its mean from
 * p.time.start_step() to odor onset (exclusive). */
double pn_evoked_rate(ModelParams const& p, Matrix const& pn_t, Eigen::Index row) {
    unsigned const start = p.time.start_step();
    unsigned const on = p.time.stim.start_step();
    unsigned const off = p.time.stim.end_step();
    return row_window_mean(pn_t, row, on, off) - row_window_mean(pn_t, row, start, on);
}

/* The ORN layer's response above spontaneous to an odor delta of 1, at every step
 * (sim_ORN_layer is linear in the delta: its trace is spont plus delta times this, up
 * to rounding). */
Row unit_orn_timecourse(ModelParams const& p) {
    Matrix odor = p.time.stim.row_all();
    smoothts_exp(odor, 0.02/p.time.dt);
    Row k(1, p.time.steps_all());
    k.setZero();
    double mul = p.time.dt/p.orn.taum;
    for (unsigned t = 1; t < p.time.steps_all(); t++) {
        k(t) = k(t-1)*(1.0-mul) + odor(t)*mul;
    }
    return k;
}

/* Glomerulus g's PN trace for one odor as sim_PN_layer computes it, but with the
 * glomerulus's ORN drive above spontaneous (`orn_t`(g, .) - spont(g)) plus `shift`
 * times `unit_orn` (unit_orn_timecourse) from odor onset on. `out` (1 x
 * p.time.steps_all()) is row g of `pn_t` (the model's traces) before onset
 * (p.time.stim.start_step()), and the shifted dynamics from there; `inhA` / `inhB` are
 * the odor's LN inhibition, as computed from the model's own ORN input. With
 * p.pn.noise.sd == 0 (check_pn_preset_rates), sim_PN_layer's noise is its mean. */
void sim_PN_glom_shifted(
        ModelParams const& p, Matrix const& orn_t, Row const& inhA, Row const& inhB,
        Matrix const& pn_t, Row const& unit_orn, Eigen::Index g, double shift,
        Row& out) {
    unsigned const n = p.time.steps_all();
    unsigned const on = p.time.stim.start_step();
    out = pn_t.row(g);
    double const orn_spont = p.orn.data.spont(g);
    double const spont =
        orn_spont*p.pn.inhsc/(p.orn.data.spont.sum()+p.pn.inhadd);
    // (sim_PN_layer's inh_PN at the start of step `on`: from step on-1's LN inhibition,
    // and 0 before step 1's)
    double inh_PN = on >= 2 ?
        p.pn.inhsc/(p.pn.inhadd+0.25*inhA(on-1)+0.75*inhB(on-1)) : 0.0;
    for (unsigned t = on; t < n; t++) {
        double orn_delta = (orn_t(g, t-1) - orn_spont) + shift*unit_orn(t-1);
        double dPNdt = -out(t-1) + spont;
        dPNdt += 200.0*std::tanh((orn_delta+p.pn.offset)*p.pn.tanhsc/200.0*inh_PN);
        dPNdt += p.pn.noise.mean;
        inh_PN = p.pn.inhsc/(p.pn.inhadd+0.25*inhA(t)+0.75*inhB(t));
        double v = out(t-1) + dPNdt*p.time.dt/p.pn.taum;
        out(t) = 0.0 < v ? v : 0.0;
    }
}

/* A root of `f` in [a, b], with fa = f(a) and fb = f(b) of opposite signs (or one 0), by
 * Brent's method (as Numerical Recipes' zbrent): returns as soon as |f| <= ftol, or when
 * the bracket can not shrink further, or after `max_iter` evaluations (the caller checks
 * the value there). */
template<class F>
double brent_root(F&& f, double a, double b, double fa, double fb, double ftol,
        int max_iter) {
    double const eps = std::numeric_limits<double>::epsilon();
    double c = b, fc = fb, d = b - a, e = d;
    for (int iter = 0; iter < max_iter; iter++) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
            c = a; fc = fa; e = d = b - a;
        }
        if (std::abs(fc) < std::abs(fb)) {
            a = b; b = c; c = a;
            fa = fb; fb = fc; fc = fa;
        }
        double tol1 = 2.0*eps*std::abs(b) + std::numeric_limits<double>::min();
        double xm = 0.5*(c - b);
        if (std::abs(fb) <= ftol || std::abs(xm) <= tol1) {
            return b;
        }
        if (std::abs(e) >= tol1 && std::abs(fa) > std::abs(fb)) {
            double s = fb/fa, pp, q;
            if (a == c) {
                pp = 2.0*xm*s;
                q = 1.0 - s;
            } else {
                q = fa/fc;
                double r = fb/fc;
                pp = s*(2.0*xm*q*(q - r) - (b - a)*(r - 1.0));
                q = (q - 1.0)*(r - 1.0)*(s - 1.0);
            }
            if (pp > 0.0) {
                q = -q;
            }
            pp = std::abs(pp);
            double min1 = 3.0*xm*q - std::abs(tol1*q);
            double min2 = std::abs(e*q);
            if (2.0*pp < (min1 < min2 ? min1 : min2)) {
                e = d;
                d = pp/q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        b += std::abs(d) > tol1 ? d : (xm >= 0.0 ? tol1 : -tol1);
        fb = f(b);
    }
    return b;
}

/* Sets each PN with a finite entry in column `odor` of rv.pn.preset_rates to that rate in
 * rv.pn.sims[odor] (as rv.pn.preset_rates says), after sim_PN_layer has simulated the
 * odor. `unit_orn` is unit_orn_timecourse(p). */
void apply_pn_preset_rates(
        ModelParams const& p, RunVars& rv, unsigned odor, Row const& unit_orn) {
    Matrix& pn_t = rv.pn.sims[odor];
    Matrix const& orn_t = rv.orn.sims[odor];
    Row const& inhA = rv.ln.inhA.sims[odor];
    Row const& inhB = rv.ln.inhB.sims[odor];
    check(pn_t.cols() == Eigen::Index(p.time.steps_all()));
    check(orn_t.cols() == pn_t.cols());

    Row trace(1, p.time.steps_all());
    for (Eigen::Index g = 0; g < pn_t.rows(); g++) {
        double const r = rv.pn.preset_rates(g, odor);
        if (std::isnan(r)) {
            continue;
        }
        double const f0 = pn_evoked_rate(p, pn_t, g) - r;
        if (std::abs(f0) <= PN_PRESET_RATE_TOL) {
            // (the model's own rate: its trace, bit for bit)
            continue;
        }
        // f(shift): the rate of the trace at that shift, minus the given rate
        // (non-decreasing in the shift)
        auto f = [&](double shift) {
            sim_PN_glom_shifted(p, orn_t, inhA, inhB, pn_t, unit_orn, g, shift, trace);
            return pn_evoked_rate(p, trace, 0) - r;
        };
        // bracket: from the model's drive (shift 0) out, by factors of 4, up or down
        double const dir = f0 < 0.0 ? 1.0 : -1.0;
        double a = 0.0, fa = f0;
        double b = dir, fb = f(b);
        while (dir*fb < -PN_PRESET_RATE_TOL && std::abs(b) < PN_PRESET_SHIFT_MAX) {
            a = b;
            fa = fb;
            b = std::abs(4.0*b) < PN_PRESET_SHIFT_MAX ? 4.0*b : dir*PN_PRESET_SHIFT_MAX;
            fb = f(b);
        }
        if (dir*fb < -PN_PRESET_RATE_TOL) {
            double const other = f(-b) + r;
            double const lo = dir > 0.0 ? other : fb + r;
            double const hi = dir > 0.0 ? fb + r : other;
            throw std::invalid_argument(cat(std::setprecision(10),
                "rv.pn.preset_rates(", g, ", ", odor, ") = ", r, " Hz (glomerulus row ",
                g, ", odor column ", odor, ") is outside the odor-evoked rates the PN "
                "stage can reach for that glomerulus and odor (", lo, " to ", hi,
                " Hz; pn_rate_bounds)"
            ));
        }
        double shift = b;
        if (std::abs(fb) > PN_PRESET_RATE_TOL) {
            shift = brent_root(f, a, b, fa, fb, PN_PRESET_RATE_TOL, 200);
        }
        double const err = f(shift);
        if (!(std::abs(err) <= PN_PRESET_RATE_TOL)) {
            throw std::runtime_error(cat(std::setprecision(10),
                "rv.pn.preset_rates(", g, ", ", odor, ") = ", r, " Hz: no ORN drive "
                "shift found giving the rate to within ", PN_PRESET_RATE_TOL, " Hz "
                "(off by ", err, " Hz at shift ", shift, ")"
            ));
        }
        pn_t.row(g) = trace;
    }
}

Matrix pn_evoked_rates(ModelParams const& p, RunVars const& rv) {
    check_pn_rate_windows(p);
    Matrix out(get_ngloms(p), get_nodors(p));
    out.setConstant(std::numeric_limits<double>::quiet_NaN());
    for (unsigned i : get_simlist(p)) {
        Matrix const& pn_t = rv.pn.sims[i];
        // (not after remove_all_pretime)
        check(pn_t.cols() == Eigen::Index(p.time.steps_all()));
        check(pn_t.rows() == out.rows());
        for (Eigen::Index g = 0; g < pn_t.rows(); g++) {
            out(g, i) = pn_evoked_rate(p, pn_t, g);
        }
    }
    return out;
}

void pn_rate_bounds(ModelParams const& p, RunVars const& rv, Matrix& lo, Matrix& hi) {
    check_pn_rate_windows(p);
    check(p.pn.noise.sd == 0.0);
    lo.resize(get_ngloms(p), get_nodors(p));
    hi.resize(get_ngloms(p), get_nodors(p));
    lo.setConstant(std::numeric_limits<double>::quiet_NaN());
    hi.setConstant(std::numeric_limits<double>::quiet_NaN());
    Row const unit_orn = unit_orn_timecourse(p);
    std::vector<unsigned> simlist = get_simlist(p);
    OmpExceptionCapture exc;
#pragma omp parallel for
    for (unsigned j = 0; j < simlist.size(); j++) {
        exc.run([&] {
            unsigned i = simlist[j];
            Matrix const& pn_t = rv.pn.sims[i];
            Matrix const& orn_t = rv.orn.sims[i];
            check(pn_t.cols() == Eigen::Index(p.time.steps_all()));
            check(orn_t.cols() == pn_t.cols());
            Row trace(1, p.time.steps_all());
            for (Eigen::Index g = 0; g < pn_t.rows(); g++) {
                sim_PN_glom_shifted(p, orn_t, rv.ln.inhA.sims[i], rv.ln.inhB.sims[i],
                    pn_t, unit_orn, g, -PN_PRESET_SHIFT_MAX, trace
                );
                lo(g, i) = pn_evoked_rate(p, trace, 0);
                sim_PN_glom_shifted(p, orn_t, rv.ln.inhA.sims[i], rv.ln.inhB.sims[i],
                    pn_t, unit_orn, g, PN_PRESET_SHIFT_MAX, trace
                );
                hi(g, i) = pn_evoked_rate(p, trace, 0);
            }
        });
    }
    exc.rethrow();
}

// NOTE: this seems to only have ever been called from run_FFAPL_sims, which was only
// ever called manually (between run_PN_sims and run_KC_sims calls), and thus is not
// suitable for including feedback from overall APL activity (e.g. that includes input
// from KCs)
void sim_FFAPL_layer(
        ModelParams const& p, RunVars const& rv,
        Matrix const& pn_t,
        Vector& ffapl_t, Vector& coef_t) {
    ffapl_t.setZero();
    coef_t.setZero();

    // TODO equiv to current calc? delete
    //Column pn_spont = p.orn.data.spont*p.pn.inhsc/(p.orn.data.spont.sum()+p.pn.inhadd);
    Column pn_spont = sample_PN_spont(p, rv);

    double (*coef_calc)(ModelParams const&, Column const&, Column const&);
    coef_calc =
        p.ffapl.coef == "gini" ? ffapl_coef_gini :
        p.ffapl.coef == "lts" ? ffapl_coef_lts :
        (abort(), nullptr);

    double dVdt;
    for (unsigned t = 1; t < p.time.steps_all(); t++) {
        coef_t(t) = coef_calc(p, pn_t.col(t-1), pn_spont);
        dVdt = -ffapl_t(t-1) + p.ffapl.w*coef_t(t)*pn_t.col(t-1).sum();
        ffapl_t(t) = ffapl_t(t-1) + dVdt*p.time.dt/p.ffapl.taum;
    }

    double spont = ffapl_t(p.time.stim.start_step()-1);
    if (p.ffapl.nneg) {
        ffapl_t = (spont < ffapl_t.array()).select(ffapl_t, spont);
    }
    if (p.ffapl.zero) {
        ffapl_t = ffapl_t.array() - spont;
    }
}

// TODO how to make last 3 (now, >3...) params optional?
void sim_KC_layer(
    ModelParams const& p, RunVars const& rv,
    Matrix const& pn_t, Vector const& ffapl_t,
    Matrix& Vm, Matrix& spikes, Matrix& nves, Matrix& inh, Matrix& Is,
    Matrix& claw_sims, Matrix& bouton_sims, Matrix& Is_from_kcs, Matrix& Is_from_pns,
    unsigned odor) {
    /* Args:
     * - odor: index of this odor's column in p.orn.data.delta (as for rv.pn.sims), to
     *   select its column of rv.kc.ext_inh / rv.pn.bouton_ext_inh
     * - inh: APL potential timeseries
     * - Is: KC->APL synapse current (across all KCs) timeseries
     * */

    Vm.setZero();
    spikes.setZero();
    // TODO why setOnes here?
    nves.setOnes();
    inh.setZero();
    Is.setZero();

    // TODO just set this automatically (to wPNKC.cols()) if wPNKC.cols() >
    // get_ngloms(p)?
    // TODO also use NaN here?
    Is_from_kcs.setZero();
    Is_from_pns.setZero();
    if (p.pn.n_total_boutons > 0) {
        // TODO TODO should some parameter exist for like a bouton time constant
        // (or moving average window?), something with which to balance effect of APL vs
        // PN feedforward activity (will i actually want to try something other than
        // existing time constants for KC<>APL interactions? need to track per-bouton
        // dynamics then?)
        // TODO also initialize most other things w/ NAN (-> also check no NAN after)
        // TODO TODO is there some reason the loop starts from 3001 (t+1) instead
        // of 3000 (t)? first entry in this will still be NaN, unless that is changed
        bouton_sims.setConstant(NAN);
    } else {
        check(!p.pn.preset_wAPLPN);
        check(!p.pn.preset_wPNAPL);
    }

    unsigned n_claws = 0;
    if (p.kc.wPNKC_one_row_per_claw) {
        // TODO change to use same variable as everywhere else we get # claws,
        // for consistency (or at least check we have already asserted it
        // matches this...)
        n_claws = rv.kc.claw_to_kc.size();
        // TODO try to move outside of sim_KC_layer (at least the resize()?)?
        // (still need? delete?)
        // TODO this able to correct for initial size not being specified
        // correctly? (yes, seems so. may be slower doing it in here tho)
        claw_sims.resize(n_claws, p.time.steps_all());

        claw_sims.setZero();
    }

    // if true, inh/Is have one row per APL unit (rather than one row)
    bool const apl_units = p.kc.n_apl_units > 1;
    // the curve between the APL's potential and its inhibition, at each site (see
    // p.kc.apl_curve_claws; checked in run_KC_sims / fit_sparseness)
    bool const curve_claws = p.kc.apl_curve_claws;
    bool const curve_boutons = p.kc.apl_curve_boutons;
    auto const curve = [&p](double A) { return apl_curve(p, A); };
    // total coupling conductance of each APL unit (for coupling currents
    // sum_v coupling(u, v) * (inh(v) - inh(u)))
    Column apl_unit_coupling_sums;
    if (apl_units) {
        apl_unit_coupling_sums = rv.kc.apl_unit_coupling * Column::Ones(
            p.kc.n_apl_units, 1
        );
    }

    // KC-KC inhibition (see p.kc.use_kc_kc_inh): each KC's synaptic output
    // (nves * spikes) low-pass filtered into kc_kc_activity (in Hz), with forward Euler
    // steps of da/dt = (-a + nves(t-1) * spikes(t-1) / dt) / tau, i.e.
    // a(t) = (1 - dt/tau) * a(t-1) + nves(t-1) * spikes(t-1) / tau
    bool const kc_kc_inh = p.kc.use_kc_kc_inh;
    Column kc_kc_activity;
    if (kc_kc_inh) {
        kc_kc_activity = Column::Zero(p.kc.N, 1);
    }
    double const kc_kc_decay = 1.0 - p.time.dt / p.kc.kc_kc_tau;

    // feedback cells (e.g. MB-C1; see p.kc.use_mbc1): each cell's activity filters its
    // input from the KCs' synaptic output, as kc_kc_activity filters each KC's,
    // m(t) = (1 - dt/tau) * m(t-1) + wKCMBC1 * (nves(t-1) * spikes(t-1)) / tau
    bool const mbc1 = p.kc.use_mbc1;
    Column mbc1_activity;
    if (mbc1) {
        mbc1_activity = Column::Zero(rv.kc.wKCMBC1.rows(), 1);
    }
    double const mbc1_decay = 1.0 - p.time.dt / p.kc.mbc1_tau;

    // refractory period and spike-frequency adaptation (see p.kc.refractory_period,
    // p.kc.adapt_inc): the steps each KC is still refractory for, and each KC's
    // adaptation variable (its threshold is thr + adapt * |thr|)
    unsigned const refr_steps = kc_refractory_steps(p);
    bool const kc_refractory = refr_steps > 0;
    bool const kc_adapt = p.kc.adapt_inc > 0;
    std::vector<unsigned> refr_left;
    if (kc_refractory) {
        refr_left.assign(p.kc.N, 0);
    }
    Column kc_adaptation;
    double kc_adapt_decay = 1.0;
    if (kc_adapt) {
        kc_adaptation = Column::Zero(p.kc.N, 1);
        kc_adapt_decay = std::exp(-p.time.dt / p.kc.adapt_tau);
    }
    // threshold accommodation (see p.kc.accom_k): each KC's low-pass of its potential
    // above rest (its spontaneous input), which raises its threshold by accom_k times it
    bool const kc_accom = p.kc.accom_k > 0;
    Column kc_accom_lp;
    double kc_accom_decay = 1.0;
    double kc_accom_gain = 0.0;
    if (kc_accom) {
        check(rv.kc.spont_in.rows() == Eigen::Index(p.kc.N) &&
            rv.kc.spont_in.cols() == 1
        );
        kc_accom_lp = Column::Zero(p.kc.N, 1);
        kc_accom_decay = std::exp(-p.time.dt / p.kc.accom_tau);
        kc_accom_gain = 1.0 - kc_accom_decay;
    }

    // vesicle depletion at PN boutons (see p.pn.bouton_ves_p): available pool fraction
    // and un-depleted (release-driving) rate of each bouton at the previous step, both
    // starting at the steady state for spontaneous activity
    Column bouton_pool;
    Column bouton_rate_prev;
    if (p.pn.bouton_ves_p > 0) {
        // (of length # boutons, as checked in run_KC_sims / fit_sparseness)
        bouton_rate_prev = sample_PN_spont(p, rv).array().max(0.0).matrix();
        bouton_pool = bouton_pool_steady_state(p, bouton_rate_prev);
    }

    // odor-specific external inhibition of KCs (at the soma) and boutons (see
    // rv.kc.ext_inh / rv.pn.bouton_ext_inh), as a step while the odor is on (same steps
    // as the ORN input, in sim_ORN_layer)
    bool const kc_ext_inh = use_kc_ext_inh(rv);
    Column kc_ext_inh_odor;
    if (kc_ext_inh) {
        kc_ext_inh_odor = p.kc.ext_inh_scale * rv.kc.ext_inh.col(odor);
    }
    Column bouton_ext_inh_odor;
    if (use_bouton_ext_inh(rv)) {
        bouton_ext_inh_odor = p.kc.ext_inh_scale * rv.pn.bouton_ext_inh.col(odor);
    }
    // (passed to pn_to_kc_drive_at_t outside the stimulus window)
    Column const no_bouton_ext_inh;
    unsigned const stim_start_step = p.time.stim.start_step();
    unsigned const stim_end_step = p.time.stim.end_step();

    float use_ffapl = float(!p.kc.ignore_ffapl);
    for (unsigned t=p.time.start_step()+1; t < p.time.steps_all(); t++) {
        bool const stim_on = (t >= stim_start_step) && (t < stim_end_step);
        // TODO also declare size of vector here (currently done inside
        // pn_to_kc_drive_at_t)?
        // TODO doc if bouton_sims isn't used (except in wPNKC_one_row_per_claw=true
        // case)
        //
        // this will also initialize bouton_sims.col(t) to values from pn_t.col(t),
        // if appropriate
        // TODO TODO TODO TODO if this is going to be what i use to initialize
        // bouton_sims, shouldn't it also be subtracting the inhibition?
        // APL inhibition onto each claw (or KC) and bouton (latter only used if
        // p.pn.preset_wAPLPN)
        Column kc_inh;
        Column bouton_inh;
        if (!apl_units) {
            // (the curve, at a site whose switch is on, of the APL's potential)
            kc_inh = rv.kc.wAPLKC * (curve_claws ? curve(inh(t-1)) : inh(t-1));
            if (p.pn.preset_wAPLPN) {
                bouton_inh = rv.pn.wAPLPN * (
                    curve_boutons ? curve(inh(t-1)) : inh(t-1)
                );
            }
        } else if (!curve_claws && !curve_boutons) {
            kc_inh = rv.kc.wAPLKC.cwiseProduct(rv.kc.wAPLKC_units * inh.col(t-1));
            if (p.pn.preset_wAPLPN) {
                bouton_inh = rv.pn.wAPLPN.cwiseProduct(
                    rv.pn.wAPLPN_units * inh.col(t-1)
                );
            }
        } else {
            // the curve of each unit's own potential, before the sum over each claw's
            // (bouton's) shares of the units
            Column const inh_prev = inh.col(t-1);
            Column const inh_curved = inh_prev.unaryExpr(curve);
            kc_inh = rv.kc.wAPLKC.cwiseProduct(
                rv.kc.wAPLKC_units * (curve_claws ? inh_curved : inh_prev)
            );
            if (p.pn.preset_wAPLPN) {
                bouton_inh = rv.pn.wAPLPN.cwiseProduct(
                    rv.pn.wAPLPN_units * (curve_boutons ? inh_curved : inh_prev)
                );
            }
        }
        Eigen::VectorXd pn_drive = pn_to_kc_drive_at_t(p, rv, pn_t, t,
            bouton_sims, bouton_inh, bouton_pool, bouton_rate_prev,
            stim_on ? bouton_ext_inh_odor : no_bouton_ext_inh
        );
        // TODO check pn_drive is shape we expect (should change depending on
        // wPNKC_one_row_per_claw=true/false)? already done at end of above fn?

        // TODO (delete? replace this separate vector w/ claw_sims.col(t)?
        // (should be same, but maybe confirm w/ repro test? overkill...)
        // TODO update comment wording. inh(t-1) is a scalar, no?
        // (still accurate that LHS and RHS of `-` are same shape...)
        //
        // all of these have 1 col and #-claws rows (e.g. 9472),
        // as does claw_sims.col(t)
        // TODO TODO TODO check indexing of both sides of this
        // (maybe it's pn_drive that is wrong? if either. can't be, since we can
        // recreate claw_sims in python, at least when inhibition is disabled)
        Eigen::VectorXd pn_drive_with_inh;
        if (!p.kc.apl_inh_divisive) {
            pn_drive_with_inh = pn_drive - kc_inh;
        } else {
            // divisive (shunting): x / (1 + max(i, 0))
            check(kc_inh.size() == pn_drive.size());
            pn_drive_with_inh = (
                pn_drive.array() / (1.0 + kc_inh.array().max(0.0))
            ).matrix();
        }

        if (p.kc.wPNKC_one_row_per_claw) {
            if (!p.kc.claw_dynamics) {
                claw_sims.col(t) = pn_drive_with_inh;
            } else {
                // TODO TODO should KC spiking (somewhat?) reset claw dynamics?
                Eigen::VectorXd dclawdt = (
                    -claw_sims.col(t-1) + pn_drive_with_inh
                ).array();
                claw_sims.col(t) = claw_sims.col(t-1) + dclawdt*p.time.dt/p.kc.claw_tau;
            }

            // TODO TODO TODO only apply this before calculating KC activity, not to
            // claw_sims themselves (esp in case where we have claw_dynamics)
            // TODO TODO i'm thinking i want to test the case where the claws can go
            // negative, but they don't propagate that to the KC. add a separate flag as
            // to whether any net inh per claw can propagate to the KC?
            if (!p.kc.allow_net_inh_per_claw) {
                // there typically will be claws that would get sent negative b/c of
                // inhibition, so we do need to clip if we want to avoid single
                // claws contribution inhibition exceeding their excitation
                // TODO see other comment about `auto const` issue
                auto const claw_drives_lt0 = claw_sims.col(t).array() < 0;
                //auto const claw_drives_lt0 = (claw_sims.col(t).array() < 0).eval();
                // replace per-claw drives to min of 0
                claw_sims.col(t) = claw_drives_lt0.select(0.0, claw_sims.col(t));
                // TODO make conditional (/delete)
                check(claw_sims.col(t).minCoeff() >= 0);
            }
        }

        if (!apl_units) {
            double dIsdt = -Is(t-1);
            // dIsdt_from_spiking is change in KC synaptic dynamics, which then drive APL
            // through Is. not directly driving APL.
            double dIsdt_from_spiking = 0.0;
            double kc_apl_drive;
            double bouton_apl_drive = 0.0;
            // NOTE: pn_claw_to_apl=false if wPNKC_one_row_per_claw=false (checked at
            // start of run_KC_sims)
            if (!p.kc.pn_claw_to_apl) {
                // APL activity depends on KC spiking, which filters through synaptic
                // dynamics in Is (currently one scalar shared across all KCs)
                kc_apl_drive = Is(t-1);

                // TODO is this multiplication elementwise? is that the point if
                // .array()? (with matrices, by default, docs say it would be
                // matrix-matrix multiplication)
                // Calculate the KC-level activity, a vector of size (p.kc.N, 1)
                Eigen::VectorXd kc_activity = (
                    nves.col(t-1).array() * spikes.col(t-1).array()
                ).matrix();

                if (p.kc.wPNKC_one_row_per_claw) {
                    // TODO delete assertion eventually? just def n_claws in here?
                    check(n_claws > 0);

                    // TODO replace w/ duplicate_vals_for_each_subunit_id and
                    // sum_across_claws_within_each_kc (need to support Eigen Vector in
                    // duplicate_..., if doesn't already [can indexing be same as a
                    // std::vector?]?)
                    // TODO need to pass a fn to sum_across.. to make this
                    // work, or can i precompute and pass something? how to expand
                    // kc_activity to # claws? separate fn for that?
                    for (unsigned claw=0; claw<n_claws; ++claw) {
                        unsigned kc = rv.kc.claw_to_kc[claw];
                        // TODO TODO test in python that we can recreate this dot
                        // product, as part of check that indexing is working correctly
                        // (but also separately test APL weight alignment, both for KCs
                        // and PNs), as part of test_dynamics_indexing
                        // (though would need to do more to compute Is_from_kcs here,
                        // because they have their own dynamics in this case [and only these
                        // pn_claw_to_apl=true cases])
                        dIsdt_from_spiking += rv.kc.wKCAPL(claw) * kc_activity[kc];
                    }
                    // TODO delete? get to work and replace above w/ this?
                    //dIsdt_from_spiking = sum_across_claws_within_each_kc(p, rv,
                    //    rv.kc.wKCAPL * kc_activity[kc]
                    //);
                } else {
                    // TODO TODO also test we can recreate this dot product in python
                    // (though would need to do more to compute Is_from_kcs here, because
                    // they have their own dynamics in this case [and only these
                    // pn_claw_to_apl=true cases])
                    dIsdt_from_spiking = rv.kc.wKCAPL.col(0).dot(kc_activity);
                    // TODO update all defs so wKCAPL is recognized as a vector at
                    // compile time? currently this won't compile because of that.
                    //dIsdt_from_spiking = rv.kc.wKCAPL.dot(kc_activity);
                }
                // TODO TODO some reason we shouldn't just use the same 1e4
                // scale factor in both cases, instead of just this condition?
                // TODO TODO maybe multiply by # of KCs[/claws, when appropriate] instead
                // (and by # of boutons below?)?
                // TODO use *= 1e4? matter? need to make sure we are multiplying by
                // float type?
                dIsdt_from_spiking = dIsdt_from_spiking * 1e4;
                // a spike lasts one step: scale its drive so its effect on Is does not
                // depend on the step (exactly 1 at p.time.dt == apl_spike_ref_dt)
                if (p.kc.apl_spike_ref_dt > 0) {
                    dIsdt_from_spiking *= p.kc.apl_spike_ref_dt / p.time.dt;
                }

                // TODO should i still try and see what happens when even KC spiking input
                // to APL isn't filtered through this extra integration + decay? see if it
                // really does become less well behaved somehow? (would prob immediately
                // become spikier, or at least change more in discrete steps?)
                // TODO TODO experiment w/ this being of length # claws? (each w/ their own
                // timecourse of decay? (and w/ Is also being of that shape, and storing the
                // dynamics of the decay)
                dIsdt += dIsdt_from_spiking;
            } else {
                // TODO maybe there should be a flag to also run this through (separate
                // [i.e. distinct from Is]? potentially [w/ another flag?] per-claw length)
                // dynamics, like Is?
                // (or doesn't matter, b/c already smooth enough? any reasons beyond that?)

                // TODO TODO TODO test this dot product in python too
                // APL activity (through KCs only even) does not depend on spiking.
                // Can get input directly from subthreshold claw activity here.
                kc_apl_drive = rv.kc.wKCAPL.col(0).dot(claw_sims.col(t));
                // TODO TODO dont want the 1e4 (or other?) scale factor, like
                // above? compare magnitudes in the two cases? (+ compare magnitude
                // both cases have vs bouton drive)
            }

            // NOTE: this is just going to be Is shifted by one, in pn_claw_to_apl=false
            // case. so when plotting, probably only want to plot one of the two.
            // (there is now some mb_model code that successfully asserts it is just shifted
            // by one in that case)
            Is_from_kcs(t) = kc_apl_drive;

            // TODO TODO TODO add some kind of flag so that PN>APL input is only from
            // additional PN activity beyond spontaneous?

            if (p.pn.preset_wPNAPL) {
                // TODO how to scale this relative to above tho? use
                // same scale factor from loop below? may first need to at least
                // start by checking that produces similar tuning scale outputs to
                // scale factor here?
                // TODO (delete?) if i end up trying to hardcode these, also try
                // hardcoding during thr tuning step?
                // TODO TODO (delete? already done in test_dynamics_indexing? i think so?)
                // test this indexing is correct (if we can recreate Is_from_pns, it should
                // be, right?)
                bouton_apl_drive = rv.pn.wPNAPL.col(0).dot(bouton_sims.col(t));
                Is_from_pns(t) = bouton_apl_drive;
            }

            // Why is APL drive not directly providing current, instead of causing a change
            // in current? How did ann's model work? Is this also how old matt code worked?
            // (seems so)
            //
            // Ann's model also worked this way, and she labels the corresponding
            // timeconstant [on Is] as dynamics of KC>APL synaptic transmission. it was also
            // just one scalar shared across all KCs in her code, and the smoothing of the
            // spiking responses may have made the model more well behaved, if nothing else.
            // does not seem to be mentioned in either her thesis or preprint, however.
            //
            // My implementation previously did the same for the APL inputs from both the
            // KCs (whether spiking or not) as well as directly from the boutons (when using
            // PN<>APL weights) (in my initial implementation of that).
            // Now just the component from KC spiking [and only when pn_claw_to_apl=false])
            // gets filtered through Is and its time constant.
            //
            // NOTE: kc_apl_drive is either:
            // - Is(t-1), in pn_claw_to_apl=false case, or
            // - direct input from claws, in pn_claw_to_apl=true case
            double dinhdt = -inh(t-1) + kc_apl_drive;
            if (p.pn.preset_wPNAPL) {
                dinhdt += bouton_apl_drive;
            }

            inh(t) = inh(t-1) + dinhdt*p.time.dt/p.kc.apl_taum;
            Is(t)  = Is(t-1)  + dIsdt*p.time.dt/p.kc.tau_apl2kc;
        } else {
            // Each APL unit u has its own potential (inh row u) and KC>APL synapse
            // current (Is row u), with dynamics like the single APL above, except:
            // - it only gets the fraction of each claw's (and bouton's) input onto it
            //   (rv.kc.wKCAPL_units / rv.pn.wPNAPL_units)
            // - that input is multiplied by the # of units, treating units as
            //   compartments of equal size (each w/ 1/#-units of the total leak), so that
            //   in the limit of strong coupling, all units have the potential the single
            //   APL would have
            // - it has coupling currents sum_v coupling(u, v) * (inh(v) - inh(u)), with
            //   conductances (relative to unit leak) in rv.kc.apl_unit_coupling
            //
            // weighted input from each claw, which is split across units below
            Column claw_apl_input;
            Column dIs_units_dt = -Is.col(t-1);
            Column kc_apl_drive_units;
            if (!p.kc.pn_claw_to_apl) {
                Eigen::VectorXd kc_activity = (
                    nves.col(t-1).array() * spikes.col(t-1).array()
                ).matrix();

                claw_apl_input.resize(n_claws, 1);
                for (unsigned claw=0; claw<n_claws; ++claw) {
                    claw_apl_input(claw) = rv.kc.wKCAPL(claw) *
                        kc_activity[rv.kc.claw_to_kc[claw]];
                }
                // as in the single-APL case, the spike drive does not depend on the step
                double const spike_drive = p.kc.apl_spike_ref_dt > 0 ?
                    1e4 * (p.kc.apl_spike_ref_dt / p.time.dt) : 1e4;
                dIs_units_dt += spike_drive * (rv.kc.wKCAPL_units * claw_apl_input);
                kc_apl_drive_units = Is.col(t-1);
            } else {
                claw_apl_input = rv.kc.wKCAPL.transpose().cwiseProduct(
                    claw_sims.col(t)
                );
                kc_apl_drive_units = rv.kc.wKCAPL_units * claw_apl_input;
            }
            Is_from_kcs(t) = kc_apl_drive_units.sum();

            Column apl_drive_units = kc_apl_drive_units;
            if (p.pn.preset_wPNAPL) {
                Column bouton_apl_input = rv.pn.wPNAPL.transpose().cwiseProduct(
                    bouton_sims.col(t)
                );
                Column bouton_apl_drive_units = rv.pn.wPNAPL_units * bouton_apl_input;
                Is_from_pns(t) = bouton_apl_drive_units.sum();
                apl_drive_units += bouton_apl_drive_units;
            }

            Column inh_prev = inh.col(t-1);
            Column dinh_units_dt = (
                -inh_prev + double(p.kc.n_apl_units) * apl_drive_units +
                rv.kc.apl_unit_coupling * inh_prev -
                apl_unit_coupling_sums.cwiseProduct(inh_prev)
            );
            inh.col(t) = inh_prev + dinh_units_dt * (p.time.dt / p.kc.apl_taum);
            Is.col(t) = Is.col(t-1) + dIs_units_dt * (p.time.dt / p.kc.tau_apl2kc);
        }

        // TODO TODO if i implement claw dynamics, maybe allow those to go negative, but
        // still prevent them from propagating that negative value to KC? separate flag
        // for that?

        // TODO can i use a consistent variable across the two cases (-> and
        // get rid of the conditional)?
        // TODO rename pn_drive[_with_inh] + kc_drive? still a bit confusing. downside
        // to reusing pn_drive name for what is currently kc_drive? at least then it
        // wouldn't look like it is the only case where it's of length equal to # KCs
        // (true for all of these, at least after sum_across_claws_within_each_kc
        // called, if needed)
        Column dKCdt;
        if (p.kc.wPNKC_one_row_per_claw) {
            // NOTE: kc_drive includes inh (effect of wAPLKC) here, since calculated
            // per-claw, where claw_sims.col(t) is set above
            Eigen::VectorXd kc_drive = sum_across_claws_within_each_kc(p, rv,
                saturate_claws(p, claw_sims.col(t))
            );
            // the pooled share of the inhibition the claws did not absorb (claw_sims stay
            // the clipped states; s > 0 is only allowed w/o claw dynamics, so
            // pn_drive_with_inh is each claw's net drive at t)
            if (p.kc.claw_inh_pool > 0) {
                kc_drive += p.kc.claw_inh_pool * sum_across_claws_within_each_kc(p, rv,
                    pn_drive_with_inh.array().min(0.0).matrix()
                );
            }
            dKCdt = (-Vm.col(t-1) + kc_drive).array() - use_ffapl * ffapl_t(t-1);
        } else {
            dKCdt = (
                (-Vm.col(t-1) + pn_drive_with_inh).array() - use_ffapl * ffapl_t(t-1)
            );
        }
        // (for both branches above) external inhibition at the soma, while the odor is
        // on (not clipped, as for APL inhibition in the branch without claws, and
        // KC-KC inhibition below)
        if (kc_ext_inh && stim_on) {
            dKCdt -= kc_ext_inh_odor;
        }
        // (for both branches above) KC-KC inhibition at the soma, from activity
        // including spikes at t-1 (so a spike affects other KCs' Vm from step t)
        if (kc_kc_inh) {
            kc_kc_activity = kc_kc_decay * kc_kc_activity + (
                nves.col(t-1).array() * spikes.col(t-1).array()
            ).matrix() / p.kc.kc_kc_tau;
            dKCdt -= rv.kc.wKCKC * kc_kc_activity;
        }
        // (for both branches above) the feedback cells' inhibition at the soma, from
        // the same spikes (at t-1) as KC-KC inhibition, each cell's activity above its
        // threshold (all of it at the default mbc1_thr=0)
        if (mbc1) {
            mbc1_activity = mbc1_decay * mbc1_activity + (rv.kc.wKCMBC1 * (
                nves.col(t-1).array() * spikes.col(t-1).array()
            ).matrix()) / p.kc.mbc1_tau;
            dKCdt -= rv.kc.wMBC1KC * (
                mbc1_activity.array() - p.kc.mbc1_thr
            ).max(0.0).matrix();
        }

        // TODO TODO TODO add one save* flag that enables saving of mean kc/claw and
        // bouton (if boutons enabled) activity pre/post apl inhibition. include those
        // timecourses in mb_model.plot_apl_dynamics, on claw and bouton ax
        // TODO TODO use as another step of sanity checking [mean] scales of the two
        // (weights and or activities)

        Vm.col(t) = Vm.col(t-1) + dKCdt*p.time.dt/p.kc.taum;

        // TODO only even calculate this if certain conditions met? it's not
        // used typically, right? (or at least, effectively? is that just b/c
        // it's all 1s? and why is that)?
        // TODO TODO TODO is this only for KC>APL or what?
        // TODO TODO TODO should i add similar thing (also of shape claws/kcs) to
        // integrate input to each claw (which would then let us reset the claws when
        // KCs spike, which might be meaningful)
        // TODO TODO what is overall consequence of this fn, if ves_p is enabled? (and
        // what value should it be for that?)
        // TODO TODO TODO add option to have PN spike rate go through a poisson spike
        // generator, to allow use of the same form on PN/bouton outputs? any other way
        // to easily get same effect without having spikes?
        nves.col(t) = nves.col(t-1);
        nves.col(t) += (p.time.dt *
            ((1.0 - nves.col(t-1).array()).matrix() / p.kc.tau_r) -
            (p.kc.ves_p*spikes.col(t-1).array() *
             nves.col(t-1).array()).matrix()
        );

        if (kc_adapt) {
            // (a spike at t-1 raises the KC's threshold from step t on)
            kc_adaptation = kc_adapt_decay * kc_adaptation +
                p.kc.adapt_inc * spikes.col(t-1);
        }
        if (kc_accom) {
            // (the potential at t-1, after any reset, raises the KC's threshold at t)
            kc_accom_lp = kc_accom_decay * kc_accom_lp + kc_accom_gain * (
                Vm.col(t-1) - rv.kc.spont_in
            ).array().max(0.0).matrix();
        }

        // TODO <= 0 for consistency?
        if (p.kc.n_claws_active_to_spike < 0 &&
                (kc_refractory || kc_adapt || kc_accom)) {
            // (as the branch below, KC by KC: a refractory KC is held at 0 and cannot
            // spike, an adapted KC's threshold is raised in units of itself, and an
            // accommodated KC's by accom_k times its low-passed depolarization)
            for (unsigned i = 0; i < p.kc.N; i++) {
                if (kc_refractory && refr_left[i] > 0) {
                    Vm(i, t) = 0.0;
                    refr_left[i]--;
                    continue;
                }
                double const thr0 = rv.kc.thr(i);
                double thr_i = thr0;
                if (kc_adapt) {
                    thr_i += kc_adaptation(i) * std::abs(thr0);
                }
                if (kc_accom) {
                    thr_i += p.kc.accom_k * kc_accom_lp(i);
                }
                if (Vm(i, t) > thr_i) {
                    spikes(i, t) = 1.0;
                    Vm(i, t) = 0.0;
                    if (kc_refractory) {
                        refr_left[i] = refr_steps;
                    }
                }
            }
        } else if (p.kc.n_claws_active_to_spike < 0) {
            //auto const thr_comp = Vm.col(t).array() > rv.kc.thr.array();
            // TODO fix: (same issue if Row instead of Column)
            // libolfsysm/include/Eigen/src/Core/util/XprHelper.h:816:96: error:
            // static assertion failed:
            // YOU_MIXED_DIFFERENT_NUMERIC_TYPES__YOU_NEED_TO_USE_THE_CAST_METHOD_OF_MATRIXBASE_TO_CAST_NUMERIC_TYPES_EXPLICITLY
            //thr_comp = Vm.col(t).array() > rv.kc.thr.array();

            // TODO this solution also work in newer instance of
            // similar issue i'm having in fit_sparseness? or already tried this
            // code there? (have something working there, but would be good to
            // check it's consistent if it can be)
            // TODO see other comment about `auto const` issue
            auto const thr_comp = Vm.col(t).array() > rv.kc.thr.array();
            //auto const thr_comp = (Vm.col(t).array() > rv.kc.thr.array()).eval();
            // TODO de-dupe after fixing
            // either go to 1 or _stay_ at 0.
            spikes.col(t) = thr_comp.select(1.0, spikes.col(t));
            // (no refractory period here: see p.kc.refractory_period and the branch
            // above)
            // very abrupt repolarization!
            Vm.col(t) = thr_comp.select(0.0, Vm.col(t));
            //
        } else {
            // TODO what type is this? how to avoid compilation error about
            // mixing types below?
            auto const claw_thr_comp = claw_sims.col(t).array() > rv.kc.thr.array();
            // TODO see other comment about `auto const` issue
            //auto const claw_thr_comp = (claw_sims.col(t).array() > rv.kc.thr.array()).eval();

            // NOTE: cast<double>() seems required to avoid compilation time
            // Eigen complaint about mixing types here. Presumably the
            // inequality above gives us something with int (unsigned?) type?
            // TODO how to check type of above? just assign into a fixed type
            // until it works?
            // https://stackoverflow.com/questions/23946658
            Eigen::VectorXd n_claws_active = sum_across_claws_within_each_kc(p,
                rv, claw_thr_comp.cast<double>()
            );

            if (kc_refractory) {
                // (only blocks spikes of refractory KCs, holding their Vm at 0, as in
                // the per-KC branch above)
                for (unsigned i = 0; i < p.kc.N; i++) {
                    if (refr_left[i] > 0) {
                        Vm(i, t) = 0.0;
                        refr_left[i]--;
                    } else if (n_claws_active(i) >= p.kc.n_claws_active_to_spike) {
                        spikes(i, t) = 1.0;
                        Vm(i, t) = 0.0;
                        refr_left[i] = refr_steps;
                    }
                }
            } else {
                // TODO see other comment about `auto const` issue
                auto const thr_comp =
                    n_claws_active.array() >= p.kc.n_claws_active_to_spike;
                //auto const thr_comp = (n_claws_active.array() >= p.kc.n_claws_active_to_spike).eval();

                // TODO TODO de-dupe after fixing (these last two lines are same as in
                // above. any issue w/ moving below conditional? was it just thr_comp def
                // that had an issue?)
                // either go to 1 or _stay_ at 0.
                spikes.col(t) = thr_comp.select(1.0, spikes.col(t));
                // TODO TODO just have Vm entirely undefined in this case (all NaN/0 or
                // something)? still used for anything (would prob be incorrect if
                // so...)?
                // very abrupt repolarization!
                Vm.col(t) = thr_comp.select(0.0, Vm.col(t));
                //
            }

            // TODO also want to de/re-polarize claws? make sense (w/ and w/o?)?
        }
        // TODO restore here after de-duping above (/delete)
        // either go to 1 or _stay_ at 0.
        //spikes.col(t) = thr_comp.select(1.0, spikes.col(t));
        // very abrupt repolarization!
        //Vm.col(t) = thr_comp.select(0.0, Vm.col(t));
    }
    // TODO TODO assert nves is all 1, if ves_p == 0 (which it should be)?
    // TODO add assertion that checks spikes max is 1? or that unique values are
    // 0/1?
}

void run_ORN_LN_sims(ModelParams const& p, RunVars& rv) {
    std::vector<unsigned> simlist = get_simlist(p);
    OmpExceptionCapture exc;
#pragma omp parallel
    {
        Matrix orn_t(get_ngloms(p), p.time.steps_all());
        Row inhA(1, p.time.steps_all());
        Row inhB(1, p.time.steps_all());
#pragma omp for
        for (unsigned j = 0; j < simlist.size(); j++) {
            exc.run([&] {
                unsigned i = simlist[j];
                sim_ORN_layer(p, rv, i, orn_t);
                sim_LN_layer(p, orn_t, inhA, inhB);
#pragma omp critical
                {
                    rv.orn.sims[i] = orn_t;
                    rv.ln.inhA.sims[i] = inhA;
                    rv.ln.inhB.sims[i] = inhB;
                }
            });
        }
    }
    exc.rethrow();
}

void run_PN_sims(ModelParams const& p, RunVars& rv) {
    std::vector<unsigned> simlist = get_simlist(p);
    check_pn_preset_rates(p, rv);
    bool const preset = use_pn_preset_rates(rv);
    Row unit_orn;
    if (preset) {
        unit_orn = unit_orn_timecourse(p);
        unsigned n_set = 0;
        for (unsigned i : simlist) {
            for (Eigen::Index g = 0; g < rv.pn.preset_rates.rows(); g++) {
                n_set += std::isnan(rv.pn.preset_rates(g, i)) ? 0 : 1;
            }
        }
        rv.log(cat("rv.pn.preset_rates: ", n_set, " PN rates set (glomerulus x odor, "
            "of the simulated odors)"
        ));
    }
    OmpExceptionCapture exc;
#pragma omp parallel for
    for (unsigned j = 0; j < simlist.size(); j++) {
        exc.run([&] {
            unsigned i = simlist[j];
            sim_PN_layer(
                    p, rv,
                    rv.orn.sims[i], rv.ln.inhA.sims[i], rv.ln.inhB.sims[i],
                    rv.pn.sims[i]);
            if (preset) {
                apply_pn_preset_rates(p, rv, i, unit_orn);
            }
        });
    }
    exc.rethrow();
}

void run_FFAPL_sims(ModelParams const& p, RunVars& rv) {
    std::vector simlist = get_simlist(p);
    OmpExceptionCapture exc;
#pragma omp parallel for
    for (unsigned j = 0; j < simlist.size(); j++) {
        exc.run([&] {
            unsigned i = simlist[j];
            sim_FFAPL_layer(
                    p, rv,
                    rv.pn.sims[i],
                    rv.ffapl.vm_sims[i], rv.ffapl.coef_sims[i]);
        });
    }
    exc.rethrow();
}

void run_KC_sims(ModelParams const& p, RunVars& rv, bool regen) {
    // TODO use this in other places i'm currently defining # claws some other
    // way?
    // TODO move this def outside of the `if (regen) { ... }` conditional?
    rv.kc.nclaws_total = rv.kc.claw_to_kc.size();

    // TODO double check python always sets p.kc.N to # KCs, never # claws
    // TODO (done? should prob be in run_KC_sims) add assertion (or at least
    // log a warning) somewhere in setup here, if p.kc.N >= n_claws (prob
    // best to err, unless some flag set explicitly allowing?)

    // only printing if not ready, so that we only print once on first call
    // (on subsequent calls, assumed we will have it =true. will fail soon if not,
    // anyway)
    if (rv.verbose && !rv.ready) {
        // TODO factor into fn also printing OpenMP version into (seems hard to reliably
        // get. delete. https://stackoverflow.com/questions/1304363)?
        // WORLD=3 MAJOR=3 MINOR=7 (world == major?)
        // TODO TODO apparently "NaN propagation" improved w/ 3.4, so maybe there are
        // issues w/ this version? update to 3.4? update past that?
        // (planning to update to 3.4.1, which is last release i see on Gitlab before
        // 5.0/5.1, for some reason. 3.4.1 seems like it might have had some bugfixes
        // backported to 3.4? was released in 2025 it seems, at least on Gitlab)
        // https://stackoverflow.com/questions/44794607
        //
        // these should be defined in Eigen/src/Core/util/Macros.h
        // https://stackoverflow.com/questions/21497064
        rv.log(cat(
            "EIGEN_WORLD_VERSION: ", EIGEN_WORLD_VERSION,
            " EIGEN_MAJOR_VERSION: ", EIGEN_MAJOR_VERSION,
            " EIGEN_MINOR_VERSION: ", EIGEN_MINOR_VERSION
        ));
        #ifdef _OPENMP
            rv.log("using OpenMP multithreading");
        #else
            rv.log("running single threaded only");
        #endif

        // TODO pretty up / include more info for completeness (now that this is more
        // permanent behind verbose flag)
        // TODO only print most of this on first call? how? (would want to then assert
        // they never change from those values, and not sure i want to add that
        // complexity...)
        rv.log(cat("get_nodors(p)=", get_nodors(p)));
        rv.log(cat("get_ngloms(p)=", get_ngloms(p)));
        rv.log(cat("p.kc.preset_wAPLKC=", p.kc.preset_wAPLKC));
        rv.log(cat("p.kc.preset_wKCAPL=", p.kc.preset_wKCAPL));
        if (p.pn.n_total_boutons > 0) {
            rv.log(cat("p.pn.preset_wAPLPN=", p.pn.preset_wAPLPN));
            rv.log(cat("p.pn.preset_wPNAPL=", p.pn.preset_wPNAPL));
        }
        rv.log(cat("p.kc.normalize_apl_weights=", p.kc.normalize_apl_weights));
        rv.log(cat("p.kc.apl_weights_kc_mean=", p.kc.apl_weights_kc_mean));
        rv.log(cat("p.kc.w[APLKC|KCAPL]_pretune_scale=", p.kc.wAPLKC_pretune_scale,
            ", ", p.kc.wKCAPL_pretune_scale
        ));
        if (p.pn.n_total_boutons > 0) {
            rv.log(cat("p.pn.w[APLPN|PNAPL]_pretune_scale=", p.pn.wAPLPN_pretune_scale,
                ", ", p.pn.wPNAPL_pretune_scale
            ));
            rv.log(cat("p.pn.bouton_ves_p=", p.pn.bouton_ves_p, ", p.pn.bouton_tau_r=",
                p.pn.bouton_tau_r
            ));
        }
        if (p.kc.apl_inh_divisive || p.pn.bouton_inh_divisive) {
            rv.log(cat("p.kc.apl_inh_divisive=", p.kc.apl_inh_divisive,
                ", p.pn.bouton_inh_divisive=", p.pn.bouton_inh_divisive
            ));
        }
        // (only if not the default, so the logs of other models do not change)
        if (p.kc.claw_inh_pool != 0) {
            rv.log(cat("p.kc.claw_inh_pool=", p.kc.claw_inh_pool));
        }
        rv.log(cat("p.kc.n_apl_units=", p.kc.n_apl_units));
        if (p.kc.use_kc_kc_inh) {
            rv.log(cat("p.kc.use_kc_kc_inh=", p.kc.use_kc_kc_inh, ", p.kc.kc_kc_tau=",
                p.kc.kc_kc_tau, ", rv.kc.wKCKC.nonZeros()=", rv.kc.wKCKC.nonZeros(),
                ", rv.kc.wKCKC.sum()=", rv.kc.wKCKC.sum()
            ));
            // (only if not the default, so the logs of other models do not change)
            if (p.kc.allow_negative_kc_kc) {
                rv.log(cat("p.kc.allow_negative_kc_kc=", p.kc.allow_negative_kc_kc,
                    ", rv.kc.wKCKC.coeffs().minCoeff()=", rv.kc.wKCKC.nonZeros() > 0 ?
                    rv.kc.wKCKC.coeffs().minCoeff() : 0.0
                ));
            }
        }
        // (only if enabled, so the logs of other models do not change)
        if (p.kc.use_mbc1) {
            rv.log(cat("p.kc.use_mbc1=", p.kc.use_mbc1, ", p.kc.mbc1_tau=",
                p.kc.mbc1_tau, ", p.kc.mbc1_thr=", p.kc.mbc1_thr, ", rv.kc.wKCMBC1: ",
                rv.kc.wKCMBC1.rows(), "x", rv.kc.wKCMBC1.cols(), " (sum ",
                rv.kc.wKCMBC1.sum(), "), rv.kc.wMBC1KC: ", rv.kc.wMBC1KC.rows(), "x",
                rv.kc.wMBC1KC.cols(), " (sum ", rv.kc.wMBC1KC.sum(), ")"
            ));
        }
        // (only if not the defaults, so the logs of other models do not change)
        if (p.kc.refractory_period != 0 || p.kc.adapt_inc != 0) {
            rv.log(cat("p.kc.refractory_period=", p.kc.refractory_period,
                " (", kc_refractory_steps(p), " steps), p.kc.adapt_inc=", p.kc.adapt_inc,
                ", p.kc.adapt_tau=", p.kc.adapt_tau
            ));
        }
        // (only if on, so the logs of other models do not change)
        if (p.kc.accom_k != 0) {
            rv.log(cat("p.kc.accom_k=", p.kc.accom_k, ", p.kc.accom_tau=",
                p.kc.accom_tau
            ));
        }
        // (only if on, so the logs of other models do not change)
        if (p.kc.apl_curve_claws || p.kc.apl_curve_boutons) {
            rv.log(cat("p.kc.apl_curve_claws=", p.kc.apl_curve_claws,
                ", p.kc.apl_curve_boutons=", p.kc.apl_curve_boutons,
                ", p.kc.apl_curve_ref=", p.kc.apl_curve_ref, ", p.kc.apl_curve_n=",
                p.kc.apl_curve_n, ", p.kc.apl_curve_ceiling=", p.kc.apl_curve_ceiling,
                ", p.kc.apl_curve_thr=", p.kc.apl_curve_thr
            ));
        }
        rv.log(cat("p.kc.wPNKC_one_row_per_claw=", p.kc.wPNKC_one_row_per_claw));
        if (p.kc.wPNKC_one_row_per_claw) {
            rv.log(cat("p.kc.allow_net_inh_per_claw=", p.kc.allow_net_inh_per_claw));
            rv.log(cat("p.kc.pn_claw_to_apl=", p.kc.pn_claw_to_apl));
            rv.log(cat("p.kc.claw_dynamics=", p.kc.claw_dynamics));
            rv.log(cat("p.kc.claw_sat=", p.kc.claw_sat, ", p.kc.claw_sat_hard=",
                p.kc.claw_sat_hard, ", p.kc.claw_thr=", p.kc.claw_thr, ", p.kc.claw_thr_width=",
                p.kc.claw_thr_width, ", p.kc.claw_thr_subgain=", p.kc.claw_thr_subgain,
                ", p.kc.claw_pow=", p.kc.claw_pow, ", p.kc.claw_pow_ref=", p.kc.claw_pow_ref
            ));
        }
        if (use_kc_ext_inh(rv) || use_bouton_ext_inh(rv)) {
            // (shapes / values are checked below)
            auto describe = [](Matrix const& w) {
                return cat(w.rows(), "x", w.cols(), " (max ",
                    w.size() > 0 ? cat(w.maxCoeff()) : std::string("-"), ")"
                );
            };
            std::string ext_inh_msg = cat("p.kc.ext_inh_scale=", p.kc.ext_inh_scale);
            if (use_kc_ext_inh(rv)) {
                ext_inh_msg += cat(", rv.kc.ext_inh: ", describe(rv.kc.ext_inh));
            }
            if (use_bouton_ext_inh(rv)) {
                ext_inh_msg += cat(", rv.pn.bouton_ext_inh: ",
                    describe(rv.pn.bouton_ext_inh)
                );
            }
            rv.log(ext_inh_msg);
        }
        rv.log(cat("p.kc.N=", p.kc.N));
        rv.log(cat("rv.kc.wPNKC.rows()=", rv.kc.wPNKC.rows()));
        rv.log(cat("rv.kc.wPNKC.cols()=", rv.kc.wPNKC.cols()));
        rv.log(cat("p.pn.n_total_boutons=", p.pn.n_total_boutons));
        // TODO delete this last one? mostly another var is currently used for this
        rv.log(cat("rv.kc.nclaws_total=", rv.kc.nclaws_total));

        // TODO also include thr_type? use_vector_thr, if true?
        rv.log(cat("p.kc.use_fixed_thr=", p.kc.use_fixed_thr));
        if (p.kc.use_vector_thr) {
            rv.log(cat("p.kc.use_vector_thr=", p.kc.use_vector_thr));
        }
        // TODO do i really not have a flag to control this for tuned thr? ig
        // that's just a separate thr_type? which? try seeing what its output looks like
        // again (including w/ new code)?
        if (p.kc.use_fixed_thr) {
            rv.log(cat("p.kc.add_fixed_thr_to_spont=", p.kc.add_fixed_thr_to_spont));
        }
        rv.log(cat("p.kc.n_spikes_for_response=", p.kc.n_spikes_for_response));
        rv.log(cat("p.kc.tune_apl_weights=", p.kc.tune_apl_weights));

        rv.log();
    }

    // TODO delete (+ replace all usage of one with the other. prob just delete
    // rv.kc.nclaws_total)
    check(rv.kc.nclaws_total == p.kc.kc_ids.size());
    //

    // TODO anything else we only want to support in one-row-per-claw cases?
    // TODO care to assert that allow_net_inh_per_claw is left at default?
    if (p.kc.pn_claw_to_apl) {
        check(p.kc.wPNKC_one_row_per_claw);
    }

    // could potentially relax, but not currently testing these cases
    if (p.pn.preset_wAPLPN || p.pn.preset_wPNAPL) {
        check(p.kc.wPNKC_one_row_per_claw);
    }

    if (p.kc.n_apl_units > 1) {
        check_apl_units(p, rv);
    }

    if (p.kc.use_kc_kc_inh) {
        check_kc_kc_inh(p, rv);
    }

    if (p.kc.use_mbc1) {
        check_mbc1(p, rv);
    }

    check(p.kc.apl_spike_ref_dt >= 0);

    // (claw_pow != 1 and claw_thr_subgain != 0 are also true for NaN)
    if (p.kc.claw_sat != 0 || p.kc.claw_thr != 0 || p.kc.claw_pow != 1.0 ||
            p.kc.claw_thr_subgain != 0) {
        check(p.kc.claw_sat >= 0);
        check(p.kc.claw_thr >= 0);
        check(p.kc.claw_thr_width >= 0);
        check(std::isfinite(p.kc.claw_thr_subgain) && p.kc.claw_thr_subgain >= 0);
        check(std::isfinite(p.kc.claw_pow) && p.kc.claw_pow > 0);
        check(std::isfinite(p.kc.claw_pow_ref) && p.kc.claw_pow_ref > 0);
        check(p.kc.wPNKC_one_row_per_claw);
        // (spiking would not depend on the summed, transformed, drive)
        check(p.kc.n_claws_active_to_spike <= 0);
    }

    // (also true for NaN, which the first check then refuses)
    if (p.kc.claw_inh_pool != 0) {
        check(std::isfinite(p.kc.claw_inh_pool) && p.kc.claw_inh_pool >= 0 &&
            p.kc.claw_inh_pool <= 1
        );
        check(p.kc.wPNKC_one_row_per_claw);
        // (claws would carry their net drive already)
        check(!p.kc.allow_net_inh_per_claw);
        // (spiking would not depend on the summed drive)
        check(p.kc.n_claws_active_to_spike <= 0);
        // (the pooled part is defined for the subtractive form, on the claws' net drive
        // at t, untransformed)
        check(!p.kc.apl_inh_divisive);
        check(!p.kc.claw_dynamics);
        check(p.kc.claw_sat == 0 && p.kc.claw_thr == 0 && p.kc.claw_pow == 1.0 &&
            p.kc.claw_thr_subgain == 0
        );
    }

    // (also false for NaN)
    check(p.pn.bouton_ves_p >= 0);
    check(p.pn.bouton_tau_r > 0);
    if (p.pn.bouton_ves_p > 0) {
        check(p.pn.n_total_boutons > 0);
    }

    check_ext_inh(p, rv);
    check_kc_spiking(p);
    check_apl_curve(p);

    if (p.kc.n_claws_active_to_spike != -1) {
        check(p.kc.n_claws_active_to_spike > 0);
        check(p.kc.wPNKC_one_row_per_claw);
        // don't support homeostatic thresholds (so neither "hstatic" or "mixed")
        check( (p.kc.thr_type == "uniform") || (p.kc.thr_type == "fixed") );

        // TODO also check that n_claws_active_to_spike is at least <= max # claws?
        // could go further and check at least the target frac of KCs have >= this many
        // claws (but may be easier to handle this checking when actually computing
        // claw threshold)
    }

    if (regen) {
        if (p.kc.wPNKC_one_row_per_claw) {

            // would almost certainly be a mistake. unlikely to ever want to test
            // 1-claw-per-KC (or some other case where some KCs have no claws, and total
            // sums up to same as # of KCs)
            check(rv.kc.nclaws_total > p.kc.N);
        } else {
            // TODO move this to default (-> delete this else)?
            rv.kc.nclaws_total = 0;
        }

        rv.log("generating new KC replicate");
        build_wPNKC(p, rv);
        // TODO move much of fit_sparseness weight initialization stuff (esp
        // for fixed thr / APL weight cases) into (unconditional, probably) section in
        // top of run_KC_sims? (don't think i have enough reason to break it out of
        // fit_sparseness currently)
        fit_sparseness(p, rv);

        // TODO delete? redundant w/ checks currently at start of fit_sparseness, at
        // least if it's true that `kc_ids.size() == claw_to_kc.size()`
        // (add assertion for this latter thing, in fit_sparseness?)?
        // (may want to move / duplicate all checks at start of fit_sparesness to end of
        // that fn tho, only if there's a change they could be resized somewhere in
        // fit_sparesness)
        if (p.kc.wPNKC_one_row_per_claw) {
            // casting LHS to unsigned to fix warning:
            //   libolfsysm/src/olfsysm.cpp:2804:39: warning: comparison of integer
            //   expressions of different signedness: ‘Eigen::Index’ {aka ‘long int’}
            //   and ‘std::vector<long long int>::size_type’ {aka ‘long unsigned int’}
            //   [-Wsign-compare]
            // check(rv.kc.wAPLKC.rows() == p.kc.kc_ids.size());
            // TODO would we also get this for check in `else`, if recompiling from
            // scratch? why not, if not? kc.N is defined as unsigned
            // this warning seems to trigger whether or not we have just compiled
            // though, so prob not...
            check(((unsigned) rv.kc.wAPLKC.rows()) == p.kc.kc_ids.size());
        } else {
            check(rv.kc.wAPLKC.rows() == p.kc.N);
        }
    } else {
        // in branch above, fit_sparseness should call this as much as we would want
        log_apl_weights(p, rv);
    }
    // should fail here if something was not properly initialized (or if we have
    // previously called remove_all_pretime)
    check(rv.ready);

    // Per-odor recording buffers are sized at RunVars construction from the save_* flags.
    // If a flag was turned on afterwards (e.g. to record spikes from an already-tuned
    // model without re-fitting it), allocate them here rather than indexing empty
    // vectors inside the parallel loop below.
    {
        unsigned const n_odors_rec = get_nodors(p);
        auto ensure_rec = [&](std::vector<Matrix>& v, bool save, int rows) {
            if (save && v.size() != n_odors_rec) {
                Matrix zeros = Matrix::Zero(rows, p.time.steps_all());
                v.assign(n_odors_rec, zeros);
            }
        };
        ensure_rec(rv.kc.vm_sims, p.kc.save_vm_sims, p.kc.N);
        ensure_rec(rv.kc.spike_recordings, p.kc.save_spike_recordings, p.kc.N);
        ensure_rec(rv.kc.nves_sims, p.kc.save_nves_sims, p.kc.N);
        ensure_rec(rv.kc.inh_sims, p.kc.save_inh_sims, 1);
        ensure_rec(rv.kc.Is_sims, p.kc.save_Is_sims, 1);
    }

    std::vector<unsigned> simlist = get_simlist(p);

    OmpExceptionCapture exc;
#pragma omp parallel
    {
        // TODO print this before tuning starts? must do in fit_sparseness #parallel
        // block then, ig?
        // TODO delete?
        #ifdef _OPENMP
        // only seems to work w/in `#pragma omp parallel` block
        // (would answer change in omp for below? hopefully not. can't even use `#pragma
        // omp single` in there)
        // currently using 12 threads, so makes sense i'm getting same one twice for 17
        // odors.
        #pragma omp single
        exc.run([&] {
            rv.log(cat("using ", omp_get_num_threads(), " threads"));
        });
        #endif
        //

        Matrix Vm_here;
        if (!p.kc.save_vm_sims) {
            Vm_here = Matrix(p.kc.N, p.time.steps_all());
        }

        Matrix spikes_here;
        if (!p.kc.save_spike_recordings) {
            spikes_here = Matrix(p.kc.N, p.time.steps_all());
        }

        Matrix nves_here;
        if (!p.kc.save_nves_sims) {
            nves_here = Matrix(p.kc.N, p.time.steps_all());
        }
        Matrix inh_here;
        if (!p.kc.save_inh_sims) {
            inh_here = Matrix(1, p.time.steps_all());
        }

        Matrix Is_here;
        if (!p.kc.save_Is_sims) {
            // TODO TODO should there be one decay per KC(/claw/bouton) (so this shape
            // of # of KCs, for 1st/2nd component of shape? maybe on top of additional
            // two dims?) (same question for Is_from_kc, as long as that is a separate
            // variable from this)
            Is_here = Matrix(1, p.time.steps_all());
        }

        // TODO just replace w/ Is? (after removing PN component from that)
        // or rename Is->Is_from_kcs? (prob want to rename all of these some other way
        // actually, or maybe just rename Is[_sims])
        Matrix Is_from_kcs;
        if (!p.kc.save_Is_sims) {
            Is_from_kcs = Matrix(1, p.time.steps_all());
        }
        // TODO TODO maybe i don't need separate dynamics for Is_from_pns (or at
        // least, not separate decay [+ not apply the Is decay for the KC>APL
        // "synapses"]. could still track for debugging
        Matrix Is_from_pns;
        if (!p.kc.save_Is_sims) {
            Is_from_pns = Matrix(1, p.time.steps_all());
        }

        // per-unit APL potential / KC>APL synapse current (inh_sims / Is_sims only
        // save mean / sum across units)
        bool const apl_units = p.kc.n_apl_units > 1;
        Matrix inh_units;
        Matrix Is_units;
        if (apl_units) {
            inh_units = Matrix(p.kc.n_apl_units, p.time.steps_all());
            Is_units = Matrix(p.kc.n_apl_units, p.time.steps_all());
        }

        Matrix claw_here;
        if (!p.kc.save_claw_sims) {
            // TODO (delete? am currently uncondtionally resizing at start of
            // sim_KC_layer tho, and i think that might have been requried...)
            // get # claws (matter? will it always be successfully resized later?)
            claw_here = Matrix(rv.kc.nclaws_total, p.time.steps_all());
        }
        // TODO why no bouton_here? fix? (oh, it's cause i was unconditionally
        // saving that one, right?)

        Matrix respcol;
        Matrix respcol_bin;
#pragma omp for
        for (unsigned j = 0; j < simlist.size(); j++) {
          exc.run([&] {
            unsigned i = simlist[j];
            Matrix& Vm_link = p.kc.save_vm_sims
                ? rv.kc.vm_sims.at(i)
                : Vm_here;
            Matrix& spikes_link = p.kc.save_spike_recordings
                ? rv.kc.spike_recordings.at(i)
                : spikes_here;
            Matrix& nves_link = p.kc.save_nves_sims
                ? rv.kc.nves_sims.at(i)
                : nves_here;
            Matrix& inh_link = p.kc.save_inh_sims
                ? rv.kc.inh_sims.at(i)
                : inh_here;
            Matrix& Is_link = p.kc.save_Is_sims
                ? rv.kc.Is_sims.at(i)
                : Is_here;
            Matrix& claw_link = p.kc.save_claw_sims
                ? rv.kc.claw_sims.at(i)
                : claw_here;

            // TODO also want to allow disabling saving of these? could be a factor of
            // 10 or so higher than size of PN sims...
            Matrix& bouton_link = rv.pn.bouton_sims.at(i);

            Matrix& Is_from_kcs_link = p.kc.save_Is_sims ? rv.kc.Is_from_kcs.at(i)
                : Is_from_kcs;
            Matrix& Is_from_pns_link = p.kc.save_Is_sims ? rv.kc.Is_from_pns.at(i)
                : Is_from_pns;

            // TODO some way to have one progress bar per thread, each filling up as the
            // threads go through time points?
            sim_KC_layer(
                p, rv, rv.pn.sims[i], rv.ffapl.vm_sims[i], Vm_link, spikes_link,
                nves_link, apl_units ? inh_units : inh_link,
                apl_units ? Is_units : Is_link, claw_link, bouton_link,
                Is_from_kcs_link, Is_from_pns_link, i
            );
            if (apl_units) {
                // these are only references to rv.kc.[inh|Is]_sims if saving those
                inh_link = inh_units.colwise().mean();
                Is_link = Is_units.colwise().sum();
                if (p.kc.save_apl_unit_sims) {
                    rv.kc.apl_unit_inh_sims.at(i) = inh_units;
                }
            }
            respcol = spikes_link.rowwise().sum();
            respcol_bin = n_spikes_to_responses(p, rv, respcol);

#pragma omp critical
            {
                rv.kc.responses.col(i) = respcol_bin;
                rv.kc.spike_counts.col(i) = respcol;
            }
          });
        }
    } // The parallel region ends here.
    exc.rethrow();

    // **ALL of the following code has been moved here, outside the parallel region,
    // to ensure it runs only after all threads have completed.**

    // TODO delete? even necessary if input has no NaNs and code is working properly?
    // (or assert on all the other outputs too?)
    check(!rv.kc.responses.hasNaN());

    // TODO TODO check all key outputs have no NaN?
    // TODO + no negative/zero, as appropriate

    double final_sp = rv.kc.responses.mean();
    rv.log(cat("average sparsity (response rate): ", final_sp));

    // TODO also assert all 0/1? at least, if some checks flag is set?
    check(p.kc.N == rv.kc.responses.rows());
    const unsigned n_odors = get_nodors(p);
    check(n_odors == rv.kc.responses.cols());
    // TODO delete? / put behind extra verbosity level?
    //if (rv.verbose) {
    //    // Per-odor response (number of active KCs and fraction per odor)
    //    for (unsigned odor=0; odor<n_odors; ++odor) {
    //        const double col_sum = rv.kc.responses.col(odor).sum();
    //        const double col_frac = col_sum / double(p.kc.N);
    //        rv.log(cat("Odor ", odor, ": active KCs = ", col_sum,
    //            " (sparsity = ", col_frac, ")"
    //        ));
    //    }
    //}
}

void remove_before(unsigned step, Matrix& timecourse) {
    Matrix intermediate = timecourse.block(
        0,                 step,
        timecourse.rows(), timecourse.cols()-step
    );
    timecourse = intermediate;
}
// TODO TODO add + set some rv flag indicating model can no longer be re-run after this.
// (cause it wouldn't give same output then, right?)
void remove_all_pretime(ModelParams const& p, RunVars& r) {
    r.log(cat("removing all pretime! model can not be re-run after this!"));
    // so that future runs of model should fail
    r.ready = false;
    auto cut = [&p](Matrix& m) {
        remove_before(p.time.start_step(), m);
    };
    // TODO delete eventually?
    unsigned n_odors = get_nodors(p);
    check(r.orn.sims.size() == n_odors);
    check(r.ln.inhA.sims.size() == n_odors);
    check(r.ln.inhB.sims.size() == n_odors);
    check(r.pn.sims.size() == n_odors);
    if (p.pn.n_total_boutons > 0) {
        check(r.pn.bouton_sims.size() == n_odors);
    }
    if (p.kc.save_vm_sims) {
        check(r.kc.vm_sims.size() == n_odors);
    }
    if (p.kc.save_spike_recordings) {
        check(r.kc.spike_recordings.size() == n_odors);
    }
    if (p.kc.save_nves_sims) {
        check(r.kc.nves_sims.size() == n_odors);
    }
    if (p.kc.save_inh_sims) {
        check(r.kc.inh_sims.size() == n_odors);
    }
    if (p.kc.save_Is_sims) {
        check(r.kc.Is_sims.size() == n_odors);
        check(r.kc.Is_from_kcs.size() == n_odors);
        check(r.kc.Is_from_pns.size() == n_odors);
    }
    if (p.kc.save_claw_sims) {
        check(r.kc.claw_sims.size() == n_odors);
    }
    if (p.kc.save_apl_unit_sims && p.kc.n_apl_units > 1) {
        check(r.kc.apl_unit_inh_sims.size() == n_odors);
    }
    //
#pragma omp parallel
    {
#pragma omp for
        for (unsigned i = 0; i < n_odors; i++) {
            cut(r.orn.sims[i]);
        }
#pragma omp for
        for (unsigned i = 0; i < n_odors; i++) {
            cut(r.ln.inhA.sims[i]);
        }
#pragma omp for
        for (unsigned i = 0; i < n_odors; i++) {
            cut(r.ln.inhB.sims[i]);
        }
#pragma omp for
        for (unsigned i = 0; i < n_odors; i++) {
            cut(r.pn.sims[i]);
            if (p.pn.n_total_boutons > 0) {
                cut(r.pn.bouton_sims[i]);
            }
        }
#pragma omp for
        for (unsigned i = 0; i < n_odors; i++) {
            // TODO only do each of these, conditional on whether it's being saved?
            if (p.kc.save_vm_sims) {
                cut(r.kc.vm_sims[i]);
            }
            if (p.kc.save_spike_recordings) {
                cut(r.kc.spike_recordings[i]);
            }
            if (p.kc.save_nves_sims) {
                cut(r.kc.nves_sims[i]);
            }
            if (p.kc.save_inh_sims) {
                cut(r.kc.inh_sims[i]);
            }
            if (p.kc.save_Is_sims) {
                cut(r.kc.Is_sims[i]);
                cut(r.kc.Is_from_kcs[i]);
                cut(r.kc.Is_from_pns[i]);
            }
            if (p.kc.save_claw_sims) {
                cut(r.kc.claw_sims[i]);
            }
            if (p.kc.save_apl_unit_sims && p.kc.n_apl_units > 1) {
                cut(r.kc.apl_unit_inh_sims[i]);
            }
        }
    }
}

std::vector<unsigned> get_simlist(ModelParams const& p) {
    if (p.sim_only.empty()) {
        std::vector<unsigned> ret(get_nodors(p));
        std::iota(std::begin(ret), std::end(ret), 0);
        return ret;
    } else { // Corrected: Use curly braces { } for the else block
        return p.sim_only;
    }
}

// TODO nicer solution to only conditionally providing this, besides the processor
// defines to exclude this code?
#ifdef HAVE_CNPY
// TODO TODO try to adapt to something that takes a std::vector<Matrix> and writes as
// one .npy file (or at least a fn to handle those, even if across multiple files. we
// typically have a list of Matrices, one per odor) (or takes an Eigen tensor and does
// the same, but we don't actually use those here)
// TODO test this first?
//
// TODO use Matrix instead of Eigen::MatrixXd?
//
// adapting some solutions in https://github.com/rogersce/cnpy/issues/56
namespace np {
    using namespace Eigen;

    // NOTE: using template like this seems to only work within a namespace like this
    //template <typename Derived>
    //void to_npy(const MatrixBase<Derived> &mat, std::string fname) {
    // this didn't work. led to many errors about failed template argument
    //void to_npy(const Matrix<Derived> &mat, std::string fname) {
    // also didn't work.
    //void to_npy(const MatrixXd<Derived> &mat, std::string fname) {
    // also didn't work.
    //void to_npy(const Eigen::Matrix &mat, std::string fname) {
    void to_npy(const Eigen::MatrixXd &mat, std::string fname) {

        // TODO need this code to handle non-Matrix stuff (everything besides `else`
        // contents)? (well, currently works as commented)
        /*
        int rows = mat.rows();
        int cols = mat.cols();
        // Vector case
        if (cols == 1) {
            // copy to std::vector
            std::vector<typename Derived::Scalar> data(rows);
            for (int i = 0; i < rows; i++) {
                data[i] = mat(i);
            }
            // save
            cnpy::npy_save(fname, &data[0], {(size_t)rows}, "w");
            return;
        } else {

            // TODO can i delete? work even w/ this?
            Eigen::Matrix<typename Derived::Scalar, Dynamic, Dynamic> tmat = mat.transpose();
            // TODO TODO need to swap rows/cols for one or both of calls below?
            Map<const Eigen::Matrix<typename Derived::Scalar, Dynamic, Dynamic>> out(
                tmat.data(), tmat.rows(), tmat.cols()
                //mat.data(), mat.rows(), mat.cols()
            );
            // save to file
            // TODO restore?
            //cnpy::npy_save(fname, out.data(), {(size_t)mat.cols(), (size_t)mat.rows()},
            // TODO need?
            cnpy::npy_save(fname, out.data(), {(size_t)tmat.cols(), (size_t)tmat.rows()},
                "w"
            );

        }
        */

        // NOTE: putting below inside the else statement (w/ same `if` code as from orig
        // answer) did not fix below. did not try w/ transposing first yet...

        // TODO can i delete? work even w/ this? (well, does compile. and does without)
        //Eigen::Matrix<typename Derived::Scalar, Dynamic, Dynamic> tmat = mat.transpose();

        // TODO TODO need to swap rows/cols for one (or both?) of calls below?
        // (assuming no transpose above. does that even help? one GH comment was saying
        // it alone wouldn't deal w/ row vs col -major order)
        // Need to reference Matrix as Eigen::Matrix, b/c of Matrix def in olfsysm.hpp.
        // Assuming input is ColMajor order (which I believe is default for Eigen).
        //Map<const Eigen::Matrix<typename Derived::Scalar, Dynamic, Dynamic, RowMajor>> out(
        // TODO is there something generic i can do other than Derived::Scalar? double
        // always ok? some way i can leave that part blank?
        Map<const Eigen::Matrix<double, Dynamic, Dynamic, RowMajor>> out(
            //tmat.data(), tmat.rows(), tmat.cols()
            // TODO TODO how to fix:
            //   libolfsysm/src/olfsysm.cpp: In instantiation of ‘void np::to_npy(const
            //   Eigen::MatrixBase<Derived>&, std::string) [with Derived =
            //   Eigen::Matrix<double, -1, -1>; std::string =
            //   std::__cxx11::basic_string<char>]’:
            //  libolfsysm/src/olfsysm.cpp:2618:49:   required from here
            //  libolfsysm/src/olfsysm.cpp:335:17: error: ‘const class
            //  Eigen::MatrixBase<Eigen::Matrix<double, -1, -1> >’ has no member named
            //  ‘data’ 335 |             mat.data(), mat.rows(), mat.cols()
            mat.data(), mat.rows(), mat.cols()
        );
        // TODO TODO TODO are there other cnpy calls i can use, to write the size
        // separately, then write the matrices one-by-one? i assume that's essentially
        // the storage order for 3-tensors?
        // TODO need?
        //cnpy::npy_save(fname, out.data(), {(size_t)tmat.cols(), (size_t)tmat.rows()},
        // TODO restore?
        cnpy::npy_save(fname, out.data(), {(size_t)mat.rows(), (size_t)mat.cols()},
            "w"
        );

    }
}

// TODO TODO implement (along w/ change to np::to_npy fn to support std::vector<Matrix>)
// saving of all into one file per variable, rather than one file per variable per odor
// TODO proper way to pass directory in C++? will assume for now directory already
// exists
// TODO TODO add (optional?) bool arg to call remove_all_pretime first?
void save_odor_dynamics(ModelParams const& p, RunVars& r, std::string path, unsigned i) {
    // TODO proper way to append filesep to path (assuming it doesn't already have it on
    // input. what if it does?)?
    // TODO also put odor index somewhere? subdir? (assuming i can make a fn to save
    // everything after testing  this as an intermediate. will try to delete fn with
    // this name)
    np::to_npy(r.orn.sims[i], path + "/orn_sims");
    np::to_npy(r.ln.inhA.sims[i], path + "/inhA_sims");
    np::to_npy(r.ln.inhB.sims[i], path + "/inhB_sims");
    np::to_npy(r.pn.sims[i], path + "/pn_sims");

    if (p.pn.n_total_boutons > 0) {
        np::to_npy(r.pn.bouton_sims[i], path + "/bouton_sims");
    }
    if (p.kc.save_vm_sims) {
        np::to_npy(r.kc.vm_sims[i], path + "/vm_sims");
    }
    if (p.kc.save_spike_recordings) {
        np::to_npy(r.kc.spike_recordings[i], path + "/spike_recordings");
    }
    if (p.kc.save_nves_sims) {
        np::to_npy(r.kc.nves_sims[i], path + "/nves_sims");
    }
    if (p.kc.save_inh_sims) {
        np::to_npy(r.kc.inh_sims[i], path + "/inh_sims");
    }
    if (p.kc.save_Is_sims) {
        np::to_npy(r.kc.Is_sims[i], path + "/Is_sims");
        np::to_npy(r.kc.Is_from_kcs[i], path + "/Is_from_kcs");
        np::to_npy(r.kc.Is_from_pns[i], path + "/Is_from_pns");
    }
    if (p.kc.save_claw_sims) {
        np::to_npy(r.kc.claw_sims[i], path + "/claw_sims");
    }
    if (p.kc.save_apl_unit_sims && p.kc.n_apl_units > 1) {
        np::to_npy(r.kc.apl_unit_inh_sims[i], path + "/apl_unit_inh_sims");
    }
}
#endif
