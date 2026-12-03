/* PyRPMD reentrant real-mass ring-polymer propagation.
 * Cyclic midpoint/Thomas + rank-two correction follows chen-yu-hao/RPMDrate
 * commit 19ba2602bad5b2145b0d0ba0716d7ba3d90a1003, _main.f90, and the
 * thermal-dRPMD implementation at 9a44d6b378d8bf835d67e1b3b7f78b27bdc84a78.
 * Original RPMDrate copyright (c) 2012 Joshua W. Allen, William H. Green,
 * Yury V. Suleimanov. Licensed under MIT; see THIRD_PARTY_NOTICES.md.
 * This implementation uses the PyRPMD [bead, atom, xyz] C-contiguous layout.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "ring_fft.h"
#include "builtin_pes.hpp"

static constexpr Py_ssize_t kCacheLineDoubles = 16;
static constexpr Py_ssize_t kOmpMinCayleyElements = 16384;
static constexpr Py_ssize_t kOmpCayleyWorkPerThread = 16384;
static constexpr Py_ssize_t kOmpMinCoordWork = 16384;
static constexpr Py_ssize_t kOmpMinSampleFreeElements = 4096;
static constexpr Py_ssize_t kOmpMinKickElements = 131072;

struct Cayley {
    Py_ssize_t beads, nd;
    int threads, scheme; // 0: Cayley BCB; 1: exact normal-mode BAB; 2: full VV.
    double dt, alpha, omega2;
    std::vector<double> mass, invdiag, lower, z1, z2;
    // Per-Cartesian-coordinate copies of mass[j/3] and dt*m*omega2. They hold
    // exactly the values the original per-coordinate expressions computed.
    std::vector<double> coordinate_mass, spring_kick;
    std::vector<double> exact_a, exact_b, exact_c;
    std::vector<double> half_a, half_b, half_c;
    std::unique_ptr<RingFFT> fourier;
    bool spectral_exact = false;
    double si[4];
    Cayley(std::vector<double> m, double beta, Py_ssize_t p, double h, int nt, int mode=0)
      : beads(p), nd(3 * static_cast<Py_ssize_t>(m.size())), threads(nt), scheme(mode),
        dt(h), alpha(.25*h*h*(p/beta)*(p/beta)), omega2((p/beta)*(p/beta)),
        mass(std::move(m)), invdiag(p,1.), lower(p,0.), z1(p,0.), z2(p,0.) {
        si[0]=si[3]=1.; si[1]=si[2]=0.;
        coordinate_mass.resize(nd); spring_kick.resize(nd);
        for (Py_ssize_t j=0;j<nd;++j) {
            coordinate_mass[j]=mass[j/3];
            spring_kick[j]=dt*coordinate_mass[j]*omega2;
        }
        if (scheme != 2) {
            fourier = std::make_unique<RingFFT>(p);
            half_a.resize(p); half_b.resize(p); half_c.resize(p);
            const double pi=std::acos(-1.);
            for (Py_ssize_t k=0;k<p;++k) {
                // Mirror frequencies explicitly, including the odd-P pair.
                const double w=2.*p/beta*std::sin(pi*std::min(k,p-k)/p);
                const double theta=.5*h*w;
                if (scheme == 1) {
                    half_a[k]=std::cos(theta);
                    half_b[k]=theta==0. ? .5*h : .5*h*std::sin(theta)/theta;
                    half_c[k]=w*std::sin(theta);
                } else {
                    const double den=std::sqrt(1.+theta*theta);
                    half_a[k]=1./den; half_b[k]=.5*h/den; half_c[k]=.5*h*w*w/den;
                }
            }
        }
        if (scheme == 1) {
            // Keep the small-ring summation path; larger power-of-two rings
            // use O(P log P) transforms in every native propagation API.
            spectral_exact = p >= 32 && fourier->radix2;
            if (spectral_exact) {
                exact_a.resize(p); exact_b.resize(p); exact_c.resize(p);
                const double pi=std::acos(-1.);
                for (Py_ssize_t k=0;k<p;++k) {
                    const double w=2.*p/beta*std::sin(pi*std::min(k,p-k)/p), theta=h*w;
                    exact_a[k]=std::cos(theta);
                    exact_b[k]=theta==0. ? h : h*std::sin(theta)/theta;
                    exact_c[k]=w*std::sin(theta);
                }
                return;
            }
            // The free-ring matrix is circulant. Store one row of each exact
            // spectral propagator; no FFT library or per-step allocation is
            // needed. Runtime is O(P^2*N), storage is O(P), including odd P.
            exact_a.assign(p,0.); exact_b.assign(p,0.); exact_c.assign(p,0.);
            const double pi=std::acos(-1.);
            for (Py_ssize_t delta=0;delta<p;++delta) {
                for (Py_ssize_t k=0;k<p;++k) {
                    const double w=2.*p/beta*std::sin(pi*k/p), theta=h*w;
                    const double weight=std::cos(2.*pi*k*delta/p)/p;
                    const double b=theta==0. ? h : h*(std::sin(theta)/theta);
                    exact_a[delta]+=weight*std::cos(theta);
                    exact_b[delta]+=weight*b;
                    exact_c[delta]+=weight*w*std::sin(theta);
                }
            }
            // Preserve the analytical centroid eigenvalues at roundoff.
            double sa=0.,sb=0.,sc=0.;
            for(Py_ssize_t k=0;k<p;++k){sa+=exact_a[k];sb+=exact_b[k];sc+=exact_c[k];}
            exact_a[0]+=1.-sa;exact_b[0]+=h-sb;exact_c[0]-=sc;
            return;
        }
        if (scheme == 2) return;
        if (p < 3) return;
        const double d=1.+2.*alpha;
        invdiag[0]=1./d;
        for (Py_ssize_t k=1;k<p;k++) {
            lower[k]=-alpha*invdiag[k-1];
            invdiag[k]=1./(d+alpha*lower[k]);
        }
        z1[0]=-alpha; z2[p-1]=-alpha;
        solve(z1.data()); solve(z2.data());
        const double a=1.+z1[p-1], b=z2[p-1], c=z1[0], d2=1.+z2[0];
        const double det=a*d2-b*c;
        if (!(det>0.) || !std::isfinite(det)) throw std::runtime_error("Cayley factorization lost precision");
        si[0]=d2/det; si[1]=-b/det; si[2]=-c/det; si[3]=a/det;
    }
    void solve(double* x) const {
        for (Py_ssize_t k=1;k<beads;k++) x[k]-=lower[k]*x[k-1];
        x[beads-1]*=invdiag[beads-1];
        for (Py_ssize_t k=beads-1;k-->0;) x[k]=(x[k]+alpha*x[k+1])*invdiag[k];
    }
    // Cayley BCB rows: two extra rows hold the rank-two correction weights.
    Py_ssize_t workspace_size() const { return (spectral_exact ? 4*beads : scheme==1 ? 2*beads : scheme==0 ? beads+2 : beads)*nd; }
    void propagate(double* q,double* p,double* workspace) const { propagate(q,q,p,workspace); }
    void propagate_serial(const double* q0,double* q,double* p,double* workspace) const {
        if (scheme==0 && beads>=3) {
            cayley_rows(q0,q,p,workspace,0,nd);
            return;
        }
        for (Py_ssize_t j=0;j<nd;j++) propagate_coordinate(q0,q,p,workspace,j);
    }
    // Out-of-place positions: reads q0 and writes q, which may alias q0. p is
    // updated in place. Every coordinate performs exactly the arithmetic of
    // the historical in-place step, so both forms are bit-identical.
    void propagate(const double* q0,double* q,double* p,double* workspace) const {
        if (scheme==0 && beads>=3) {
            // The Thomas recurrences share their coefficients for every
            // Cartesian coordinate. Sweeping complete bead rows keeps memory
            // access contiguous and hides the recurrence latency. Guard small
            // problems so barrier overhead never slows down small molecules,
            // and align thread slices to cache lines to avoid false sharing.
            const Py_ssize_t blocks=(nd+kCacheLineDoubles-1)/kCacheLineDoubles;
            if (threads>1 && beads*nd>=kOmpMinCayleyElements && blocks>=2) {
                const Py_ssize_t work_threads=std::max<Py_ssize_t>(2,(beads*nd)/kOmpCayleyWorkPerThread);
                const int nthreads=static_cast<int>(std::min<Py_ssize_t>({threads,blocks,work_threads}));
                #pragma omp parallel num_threads(nthreads)
                {
                    #ifdef _OPENMP
                    const Py_ssize_t team=omp_get_num_threads(),rank=omp_get_thread_num();
                    #else
                    const Py_ssize_t team=1,rank=0;
                    #endif
                    const Py_ssize_t b0=(rank*blocks)/team,b1=((rank+1)*blocks)/team;
                    const Py_ssize_t j0=b0*kCacheLineDoubles,j1=std::min(nd,b1*kCacheLineDoubles);
                    if (j0<j1) cayley_rows(q0,q,p,workspace,j0,j1);
                }
            } else cayley_rows(q0,q,p,workspace,0,nd);
            return;
        }
        const Py_ssize_t coord_work=(scheme==1 && !spectral_exact) ? beads*beads*nd : beads*nd;
        const Py_ssize_t blocks=(nd+kCacheLineDoubles-1)/kCacheLineDoubles;
        if (threads>1 && coord_work>=kOmpMinCoordWork && blocks>=2) {
            const Py_ssize_t work_threads=std::max<Py_ssize_t>(2,coord_work/kOmpMinCoordWork);
            const int nthreads=static_cast<int>(std::min<Py_ssize_t>({threads,blocks,work_threads}));
            #pragma omp parallel num_threads(nthreads)
            {
                #ifdef _OPENMP
                const Py_ssize_t team=omp_get_num_threads(),rank=omp_get_thread_num();
                #else
                const Py_ssize_t team=1,rank=0;
                #endif
                const Py_ssize_t b0=(rank*blocks)/team,b1=((rank+1)*blocks)/team;
                const Py_ssize_t j0=b0*kCacheLineDoubles,j1=std::min(nd,b1*kCacheLineDoubles);
                for (Py_ssize_t j=j0;j<j1;j++) propagate_coordinate(q0,q,p,workspace,j);
            }
        } else for (Py_ssize_t j=0;j<nd;j++) propagate_coordinate(q0,q,p,workspace,j);
    }
    void cayley_rows(const double* q0,double* q,double* p,double* x,Py_ssize_t j0,Py_ssize_t j1) const {
        const Py_ssize_t n=beads,dims=nd;
        // Tile into L1d-resident strips of kCacheLineDoubles coordinates so all
        // six Thomas sweeps stay in private L1/L2 cache instead of thrashing L3
        // across threads. Arithmetic per coordinate is bit-identical to untiled.
        double* lx=x+(n+2)*j0;
        for (Py_ssize_t jb=j0;jb<j1;jb+=kCacheLineDoubles) {
            const Py_ssize_t w=std::min(kCacheLineDoubles,j1-jb);
            double* c1=lx+n*w; double* c2=c1+w;
            const double* m=coordinate_mass.data()+jb;
            for (Py_ssize_t k=0;k<n;k++) {
                const double* qk=q0+k*dims+jb; const double* pk=p+k*dims+jb; double* xk=lx+k*w;
                for (Py_ssize_t jj=0;jj<w;jj++) xk[jj]=qk[jj]+.5*dt*pk[jj]/m[jj];
            }
            // solve(lx) for each coordinate.
            for (Py_ssize_t k=1;k<n;k++) {
                const double l=lower[k]; double* xk=lx+k*w; const double* xp=xk-w;
                for (Py_ssize_t jj=0;jj<w;jj++) xk[jj]-=l*xp[jj];
            }
            {
                const double d=invdiag[n-1]; double* xk=lx+(n-1)*w;
                for (Py_ssize_t jj=0;jj<w;jj++) xk[jj]*=d;
            }
            for (Py_ssize_t k=n-1;k-->0;) {
                const double d=invdiag[k]; double* xk=lx+k*w; const double* xn=xk+w;
                for (Py_ssize_t jj=0;jj<w;jj++) xk[jj]=(xk[jj]+alpha*xn[jj])*d;
            }
            {
                const double* last=lx+(n-1)*w;
                for (Py_ssize_t jj=0;jj<w;jj++) {
                    c1[jj]=si[0]*last[jj]+si[1]*lx[jj];
                    c2[jj]=si[2]*last[jj]+si[3]*lx[jj];
                }
            }
            for (Py_ssize_t k=0;k<n;k++) {
                const double a=z1[k],b=z2[k]; double* xk=lx+k*w;
                for (Py_ssize_t jj=0;jj<w;jj++) xk[jj]-=a*c1[jj]+b*c2[jj];
            }
            const double* f=spring_kick.data()+jb;
            for (Py_ssize_t k=0;k<n;k++) {
                const double* xk=lx+k*w;
                const double* xm=lx+(k==0 ? n-1 : k-1)*w;
                const double* xp=lx+(k+1==n ? 0 : k+1)*w;
                const double* qk0=q0+k*dims+jb; double* qk=q+k*dims+jb; double* pk=p+k*dims+jb;
                for (Py_ssize_t jj=0;jj<w;jj++) {
                    qk[jj]=2.*xk[jj]-qk0[jj];
                    pk[jj]-=f[jj]*(2.*xk[jj]-xm[jj]-xp[jj]);
                }
            }
        }
    }
    void propagate_coordinate(const double* q0,double* q,double* p,double* workspace,Py_ssize_t j) const {
            const Py_ssize_t n=beads, dims=nd;
            const double m=mass[j/3];
            if(n==1){ q[j]=q0[j]+dt*p[j]/m; return; }
            if(scheme==1){
                if(spectral_exact){
                    double* qr=workspace+4*j*n; double* qi=qr+n;
                    double* pr=qi+n; double* pi=pr+n;
                    for(Py_ssize_t b=0;b<n;++b){qr[b]=q0[b*dims+j];pr[b]=p[b*dims+j];qi[b]=pi[b]=0.;}
                    fourier->transform(qr,qi,nullptr);fourier->transform(pr,pi,nullptr);
                    for(Py_ssize_t k=0;k<n;++k){
                        const double xr=qr[k],xi=qi[k],vr=pr[k],vi=pi[k];
                        qr[k]=exact_a[k]*xr+exact_b[k]*vr/m;qi[k]=exact_a[k]*xi+exact_b[k]*vi/m;
                        pr[k]=exact_a[k]*vr-exact_c[k]*m*xr;pi[k]=exact_a[k]*vi-exact_c[k]*m*xi;
                    }
                    fourier->transform(qr,qi,nullptr,true);fourier->transform(pr,pi,nullptr,true);
                    for(Py_ssize_t b=0;b<n;++b){q[b*dims+j]=qr[b];p[b*dims+j]=pr[b];}
                    return;
                }
                double* qnew=workspace+2*j*n;
                double* pnew=qnew+n;
                for(Py_ssize_t b=0;b<n;++b){
                    double x=0.,v=0.;
                    for(Py_ssize_t k=0;k<n;++k){
                        const Py_ssize_t d=b>=k ? b-k : b+n-k, index=k*dims+j;
                        x+=exact_a[d]*q0[index]+exact_b[d]*p[index]/m;
                        v+=exact_a[d]*p[index]-exact_c[d]*m*q0[index];
                    }
                    qnew[b]=x;pnew[b]=v;
                }
                for(Py_ssize_t b=0;b<n;++b){q[b*dims+j]=qnew[b];p[b*dims+j]=pnew[b];}
                return;
            }
            if(scheme==2){
                double* qnew=workspace+j*n;
                const double factor=.5*dt*m*omega2;
                for(Py_ssize_t b=0;b<n;++b){
                    const Py_ssize_t index=b*dims+j;
                    const Py_ssize_t before=b==0 ? n-1 : b-1, after=b+1==n ? 0 : b+1;
                    p[index]-=factor*(2.*q0[index]-q0[before*dims+j]-q0[after*dims+j]);
                    qnew[b]=q0[index]+dt*p[index]/m;
                }
                for(Py_ssize_t b=0;b<n;++b){
                    const Py_ssize_t index=b*dims+j;
                    const Py_ssize_t before=b==0 ? n-1 : b-1, after=b+1==n ? 0 : b+1;
                    q[index]=qnew[b];
                    p[index]-=factor*(2.*qnew[b]-qnew[before]-qnew[after]);
                }
                return;
            }
            // Cayley P=2; P>=3 uses cayley_rows.
            double* x=workspace+j*n;
            for(Py_ssize_t k=0;k<n;k++) x[k]=q0[k*dims+j]+.5*dt*p[k*dims+j]/m;
            const double a=x[0],b=x[1],den=1.+4.*alpha;
            x[0]=((1.+2.*alpha)*a+2.*alpha*b)/den;
            x[1]=(2.*alpha*a+(1.+2.*alpha)*b)/den;
            for(Py_ssize_t k=0;k<n;k++) {
                q[k*dims+j]=2.*x[k]-q0[k*dims+j];
                p[k*dims+j]-=dt*m*omega2*(2.*x[k]-x[(k+n-1)%n]-x[(k+1)%n]);
            }
    }
    void sample_free(double* q,double* p,const double* noise,const double* decay,
                     const double* amplitude,const unsigned char* fixed,double* work) const {
        sample_free(q,q,p,noise,decay,amplitude,fixed,work);
    }
    // Out-of-place positions as in propagate(): reads q0, writes q (which may
    // alias q0); fixed coordinates are copied unchanged.
    void sample_free(const double* q0,double* q,double* p,const double* noise,const double* decay,
                     const double* amplitude,const unsigned char* fixed,double* work) const {
        const Py_ssize_t n=beads,dims=nd;
        const double scale0=std::sqrt(static_cast<double>(n)),scale=std::sqrt(.5*n);
        const auto run_coordinate=[&](Py_ssize_t j){
            if(fixed[j/3]){ // Fixed coordinates never enter a transform.
                if(q!=q0)for(Py_ssize_t b=0;b<n;++b)q[b*dims+j]=q0[b*dims+j];
                return;
            }
            const double m=mass[j/3];
            double* qr=work+6*j*n;double* qi=qr+n;double* pr=qi+n;double* pi=pr+n;double* temporary=pi+n;
            for(Py_ssize_t b=0;b<n;++b){qr[b]=q0[b*dims+j];pr[b]=p[b*dims+j];qi[b]=pi[b]=0.;}
            fourier->transform(qr,qi,temporary);fourier->transform(pr,pi,temporary);
            for(Py_ssize_t k=0;k<n;++k){
                const double xr=qr[k],xi=qi[k],vr=pr[k],vi=pi[k];
                double x=half_a[k]*xr+half_b[k]*vr/m,y=half_a[k]*xi+half_b[k]*vi/m;
                double u=half_a[k]*vr-half_c[k]*m*xr,v=half_a[k]*vi-half_c[k]*m*xi;
                Py_ssize_t mode;double nr,ni;
                if(k==0){mode=0;nr=scale0*noise[j];ni=0.;}
                else if(n%2==0 && k==n/2){mode=n-1;nr=scale0*noise[(n-1)*dims+j];ni=0.;}
                else{
                    const Py_ssize_t frequency=std::min(k,n-k);mode=2*frequency-1;
                    nr=scale*noise[mode*dims+j];ni=(k<n-k?-scale:scale)*noise[(mode+1)*dims+j];
                }
                const Py_ssize_t sine_mode=(k==0 || (n%2==0 && k==n/2)) ? mode : mode+1;
                u=decay[mode]*u+amplitude[mode]*nr;
                v=decay[sine_mode]*v+amplitude[sine_mode]*ni;
                qr[k]=half_a[k]*x+half_b[k]*u/m;qi[k]=half_a[k]*y+half_b[k]*v/m;
                pr[k]=half_a[k]*u-half_c[k]*m*x;pi[k]=half_a[k]*v-half_c[k]*m*y;
            }
            fourier->transform(qr,qi,temporary,true);fourier->transform(pr,pi,temporary,true);
            for(Py_ssize_t b=0;b<n;++b){q[b*dims+j]=qr[b];p[b*dims+j]=pr[b];}
        };
        const Py_ssize_t blocks=(dims+kCacheLineDoubles-1)/kCacheLineDoubles;
        if(threads>1 && n*dims>=kOmpMinSampleFreeElements && blocks>=2){
            const int nthreads=static_cast<int>(std::min<Py_ssize_t>(threads,blocks));
            #pragma omp parallel num_threads(nthreads)
            {
                #ifdef _OPENMP
                const Py_ssize_t team=omp_get_num_threads(),rank=omp_get_thread_num();
                #else
                const Py_ssize_t team=1,rank=0;
                #endif
                const Py_ssize_t b0=(rank*blocks)/team,b1=((rank+1)*blocks)/team;
                const Py_ssize_t j0=b0*kCacheLineDoubles,j1=std::min(dims,b1*kCacheLineDoubles);
                for(Py_ssize_t j=j0;j<j1;++j)run_coordinate(j);
            }
        } else {
            for(Py_ssize_t j=0;j<dims;++j)run_coordinate(j);
        }
    }
};

static const char* CAPSULE="pyrpmd.Cayley.v1";
static void destroy(PyObject* capsule){
    auto* c=static_cast<Cayley*>(PyCapsule_GetPointer(capsule,CAPSULE));
    if(c) delete c; else PyErr_Clear();
}
static PyObject* create(PyObject*,PyObject* args){
    PyObject* masses; double beta,dt; Py_ssize_t beads; int threads; const char* scheme="cayley-bcb";
    if(!PyArg_ParseTuple(args,"Odndi|s",&masses,&beta,&beads,&dt,&threads,&scheme))return nullptr;
    const std::string name(scheme);
    int mode=name=="cayley-bcb" ? 0 : name=="normal-mode-bab" ? 1 : name=="velocity-verlet" ? 2 : -1;
    if(mode<0){PyErr_SetString(PyExc_ValueError,"unknown native integration scheme");return nullptr;}
    if(!(beta>0.)||!std::isfinite(beta)||!std::isfinite(dt)||beads<1||threads<1){PyErr_SetString(PyExc_ValueError,"invalid Cayley parameters");return nullptr;}
    #ifndef _OPENMP
    if(threads>1){PyErr_SetString(PyExc_RuntimeError,"native kernel has no OpenMP support");return nullptr;}
    #endif
    PyObject* seq=PySequence_Fast(masses,"masses must be a sequence");
    if(!seq)return nullptr;
    const Py_ssize_t n=PySequence_Fast_GET_SIZE(seq);
    const Py_ssize_t width=3*static_cast<Py_ssize_t>(sizeof(double));
    if(n<1 || n>PY_SSIZE_T_MAX/(6*width) || beads>PY_SSIZE_T_MAX/(6*width*n)){Py_DECREF(seq);PyErr_SetString(PyExc_ValueError,"invalid dimensions");return nullptr;}
    std::vector<double> m;
    try { m.resize(n); } catch(const std::bad_alloc&){Py_DECREF(seq);return PyErr_NoMemory();}
    for(Py_ssize_t i=0;i<n;i++){
        m[i]=PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq,i));
        if(PyErr_Occurred()){Py_DECREF(seq);return nullptr;}
        if(!(m[i]>0.)||!std::isfinite(m[i])){Py_DECREF(seq);PyErr_SetString(PyExc_ValueError,"masses must be finite and positive");return nullptr;}
    }
    Py_DECREF(seq);
    const double omega=beads/beta, alpha=.25*dt*dt*omega*omega;
    if(!std::isfinite(omega*omega)||!std::isfinite(4.*alpha)){PyErr_SetString(PyExc_ValueError,"Cayley coefficients overflow");return nullptr;}
    const double maximum=2.*omega*std::sin(std::acos(-1.)*(beads/2)/beads);
    if(mode==2 && std::abs(dt)*maximum>=2.){PyErr_SetString(PyExc_ValueError,"velocity-Verlet ring stability requires abs(dt)*max(omega_k) < 2");return nullptr;}
    try {return PyCapsule_New(new Cayley(std::move(m),beta,beads,dt,threads,mode),CAPSULE,destroy);}
    catch(const std::bad_alloc&){return PyErr_NoMemory();}
    catch(const std::exception& e){PyErr_SetString(PyExc_ValueError,e.what());return nullptr;}
}
static bool buffer(PyObject* obj,Py_buffer* v,Py_ssize_t bytes,bool writable){
    if(PyObject_GetBuffer(obj,v,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS|(writable?PyBUF_WRITABLE:0))<0)return false;
    if(v->len!=bytes||v->itemsize!=sizeof(double)||!v->format||std::string(v->format)!="d"){
        PyBuffer_Release(v); PyErr_SetString(PyExc_ValueError,"expected a C-contiguous native float64 array of the correct size");return false;
    }
    return true;
}
static PyObject* free_step(PyObject*,PyObject* args){
    PyObject *capsule,*qo,*po;
    if(!PyArg_ParseTuple(args,"OOO",&capsule,&qo,&po))return nullptr;
    auto* c=static_cast<Cayley*>(PyCapsule_GetPointer(capsule,CAPSULE)); if(!c)return nullptr;
    const Py_ssize_t bytes=c->beads*c->nd*sizeof(double);
    Py_buffer q,p;
    if(!buffer(qo,&q,bytes,true))return nullptr;
    if(!buffer(po,&p,bytes,true)){PyBuffer_Release(&q);return nullptr;}
    if(q.buf==p.buf){PyBuffer_Release(&q);PyBuffer_Release(&p);PyErr_SetString(PyExc_ValueError,"q and p must not alias");return nullptr;}
    try {
        std::vector<double> work(c->workspace_size());
        Py_BEGIN_ALLOW_THREADS
        c->propagate(static_cast<double*>(q.buf),static_cast<double*>(p.buf),work.data());
        Py_END_ALLOW_THREADS
    }catch(const std::bad_alloc&){PyBuffer_Release(&q);PyBuffer_Release(&p);return PyErr_NoMemory();}
    PyBuffer_Release(&q);PyBuffer_Release(&p);Py_RETURN_NONE;
}
static PyObject* free_step_batch(PyObject*,PyObject* args){
    PyObject *capsule,*qo,*po;
    if(!PyArg_ParseTuple(args,"OOO",&capsule,&qo,&po))return nullptr;
    auto* c=static_cast<Cayley*>(PyCapsule_GetPointer(capsule,CAPSULE)); if(!c)return nullptr;
    const Py_ssize_t elems=c->beads*c->nd;
    const Py_ssize_t stride_bytes=elems*static_cast<Py_ssize_t>(sizeof(double));
    Py_buffer q,p;
    if(PyObject_GetBuffer(qo,&q,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)<0)return nullptr;
    if(PyObject_GetBuffer(po,&p,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)<0){PyBuffer_Release(&q);return nullptr;}
    if(q.len<=0 || q.len!=p.len || q.len%stride_bytes!=0
            || q.itemsize!=sizeof(double) || p.itemsize!=sizeof(double)
            || !q.format || !p.format || std::string(q.format)!="d" || std::string(p.format)!="d"){
        PyBuffer_Release(&q);PyBuffer_Release(&p);
        PyErr_SetString(PyExc_ValueError,"expected C-contiguous float64 [K,P,N,3] arrays");
        return nullptr;
    }
    const auto qa=reinterpret_cast<std::uintptr_t>(q.buf),pa=reinterpret_cast<std::uintptr_t>(p.buf);
    const bool overlap=(qa<=pa) ? (pa-qa<static_cast<std::uintptr_t>(q.len)) : (qa-pa<static_cast<std::uintptr_t>(p.len));
    if(overlap){
        PyBuffer_Release(&q);PyBuffer_Release(&p);
        PyErr_SetString(PyExc_ValueError,"q and p must not alias");
        return nullptr;
    }
    const Py_ssize_t count=q.len/stride_bytes;
    auto* qb=static_cast<double*>(q.buf);
    auto* pb=static_cast<double*>(p.buf);
    try {
        const Py_ssize_t wsize=c->workspace_size();
        if(count==1){
            std::vector<double> work(wsize);
            Py_BEGIN_ALLOW_THREADS
            c->propagate(qb,pb,work.data());
            Py_END_ALLOW_THREADS
        } else if(c->threads>1 && count*elems>=kOmpMinCayleyElements){
            const int nthreads=static_cast<int>(std::min<Py_ssize_t>(c->threads,count));
            std::vector<double> work(static_cast<size_t>(nthreads)*static_cast<size_t>(wsize));
            Py_BEGIN_ALLOW_THREADS
            #pragma omp parallel num_threads(nthreads)
            {
                #ifdef _OPENMP
                const Py_ssize_t tid=omp_get_thread_num();
                #else
                const Py_ssize_t tid=0;
                #endif
                double* tw=work.data()+tid*wsize;
                #pragma omp for schedule(static)
                for(Py_ssize_t k=0;k<count;++k){
                    c->propagate_serial(qb+k*elems,qb+k*elems,pb+k*elems,tw);
                }
            }
            Py_END_ALLOW_THREADS
        } else {
            std::vector<double> work(wsize);
            Py_BEGIN_ALLOW_THREADS
            for(Py_ssize_t k=0;k<count;++k){
                c->propagate_serial(qb+k*elems,qb+k*elems,pb+k*elems,work.data());
            }
            Py_END_ALLOW_THREADS
        }
    }catch(const std::bad_alloc&){PyBuffer_Release(&q);PyBuffer_Release(&p);return PyErr_NoMemory();}
    PyBuffer_Release(&q);PyBuffer_Release(&p);Py_RETURN_NONE;
}
static PyObject* kick(PyObject*,PyObject* args){
    PyObject *po,*fo;double h;int threads;
    if(!PyArg_ParseTuple(args,"OOdi",&po,&fo,&h,&threads))return nullptr;
    if(!std::isfinite(h)||threads<1){PyErr_SetString(PyExc_ValueError,"invalid kick parameters");return nullptr;}
    Py_buffer p,f;
    if(PyObject_GetBuffer(po,&p,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS|PyBUF_WRITABLE)<0)return nullptr;
    if(p.itemsize!=sizeof(double)||!p.format||std::string(p.format)!="d"){PyBuffer_Release(&p);PyErr_SetString(PyExc_ValueError,"p must be float64");return nullptr;}
    if(!buffer(fo,&f,p.len,false)){PyBuffer_Release(&p);return nullptr;}
    const Py_ssize_t n=p.len/sizeof(double); auto* dst=static_cast<double*>(p.buf); const auto* src=static_cast<const double*>(f.buf);
    Py_BEGIN_ALLOW_THREADS
    if(threads>1 && n>=kOmpMinKickElements){
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(Py_ssize_t i=0;i<n;i++)dst[i]+=h*src[i];
    } else for(Py_ssize_t i=0;i<n;i++)dst[i]+=h*src[i];
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&p);PyBuffer_Release(&f);Py_RETURN_NONE;
}
static PyObject* has_openmp(PyObject*,PyObject*){
    #ifdef _OPENMP
    Py_RETURN_TRUE;
    #else
    Py_RETURN_FALSE;
    #endif
}
static PyObject* integrator_schemes(PyObject*,PyObject*){
    return Py_BuildValue("(sss)","cayley-bcb","normal-mode-bab","velocity-verlet");
}
#include "fixed_atoms.hpp"
#include "fused.hpp"
#include "propagation.h"
#include "sampling_block.h"

static PyObject* sample_free(PyObject*,PyObject* args){
    PyObject *capsule,*qo,*po,*no,*co,*ao,*fo;
    if(!PyArg_ParseTuple(args,"OOOOOOO",&capsule,&qo,&po,&no,&co,&ao,&fo))return nullptr;
    auto* c=static_cast<Cayley*>(PyCapsule_GetPointer(capsule,CAPSULE));if(!c)return nullptr;
    if(c->scheme==2){PyErr_SetString(PyExc_ValueError,"PILE-L requires Cayley or exact normal modes");return nullptr;}
    try{
        const Py_ssize_t bytes=c->beads*c->nd*sizeof(double),modes=c->beads*sizeof(double);
        fused_blocks::Buffer q(qo,bytes,"d",true),p(po,bytes,"d",true),noise(no,bytes,"d",false),decay(co,modes,"d",false),amplitude(ao,modes,"d",false);
        Py_buffer fixed;
        if(PyObject_GetBuffer(fo,&fixed,PyBUF_FORMAT|PyBUF_C_CONTIGUOUS)<0)return nullptr;
        // Release the raw byte buffer even if a subsequent allocation fails.
        struct FixedRelease{Py_buffer* view;~FixedRelease(){PyBuffer_Release(view);}} release_fixed{&fixed};
        if(fixed.len!=c->nd/3 || fixed.itemsize!=1 || !fixed.format || std::string(fixed.format)!="B")
            throw std::invalid_argument("fixed mask must be a uint8 array with one entry per atom");
        const auto overlaps=[](const void* a,Py_ssize_t an,const void* b,Py_ssize_t bn){
            const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
            return x<=y ? y-x<static_cast<std::uintptr_t>(an) : x-y<static_cast<std::uintptr_t>(bn);
        };
        for(const auto* destination:{q.doubles(),p.doubles()}){
            if(overlaps(destination,bytes,noise.doubles(),bytes)||overlaps(destination,bytes,decay.doubles(),modes)
                    ||overlaps(destination,bytes,amplitude.doubles(),modes)||overlaps(destination,bytes,fixed.buf,fixed.len))
                throw std::invalid_argument("PILE-L input and output buffers must not alias");
        }
        if(overlaps(q.doubles(),bytes,p.doubles(),bytes))throw std::invalid_argument("q and p must not alias");
        const auto* mask=static_cast<const unsigned char*>(fixed.buf);
        for(Py_ssize_t j=0;j<c->nd/3;++j)if(mask[j]>1)throw std::invalid_argument("fixed mask entries must be 0 or 1");
        for(Py_ssize_t k=0;k<c->beads;++k){
            if(!std::isfinite(decay.doubles()[k])||decay.doubles()[k]<0.||decay.doubles()[k]>1.
                    ||!std::isfinite(amplitude.doubles()[k])||amplitude.doubles()[k]<0.)
                throw std::invalid_argument("invalid PILE-L damping or noise amplitude");
        }
        std::vector<double> work(6*c->beads*c->nd);
        {
            fused_blocks::ReleaseGIL release;
            c->sample_free(q.doubles(),p.doubles(),noise.doubles(),decay.doubles(),amplitude.doubles(),mask,work.data());
        }
        Py_RETURN_NONE;
    }catch(const std::bad_alloc&){return PyErr_NoMemory();}
    catch(const std::exception& e){if(!PyErr_Occurred())PyErr_SetString(PyExc_ValueError,e.what());return nullptr;}
}

static PyMethodDef methods[]={
 {"builtin_pes",builtin_pes::create,METH_VARARGS,"Create an immutable built-in C ABI PES context and export its addresses."},
 {"bind_pes",fused::bind_pes,METH_VARARGS,"Bind a trusted native PES; retain its lifetime owner."},
 {"run_block",fused::run_block,METH_VARARGS,"Transactional fused RPMD with the selected native integrator."},
 {"advance",fused_blocks::advance,METH_VARARGS,"RPMD blocks with the selected integrator, native RATTLE and valid-prefix failure results."},
 {"advance_sampling",fused_blocks::advance_sampling,METH_VARARGS,"PILE-L/TRPMD sampling blocks with externally supplied noise."},
 {"create",create,METH_VARARGS,"Create an immutable independent ring-propagator context."},
 {"free_step",free_step,METH_VARARGS,"Update q,p using the selected full-ring free step."},
 {"free_step_batch",free_step_batch,METH_VARARGS,"Update batched [K,P,N,3] q,p in place without transposing."},
 {"sample_free",sample_free,METH_VARARGS,"Fused half-free/PILE-L/half-free with externally supplied real-mode noise."},
 {"kick",kick,METH_VARARGS,"p += h*physical_force."},
 {"has_openmp",has_openmp,METH_NOARGS,"Whether this build supports OpenMP."},
 {"integrator_schemes",integrator_schemes,METH_NOARGS,"Canonical real-time schemes supported by all native paths."},
 {nullptr,nullptr,0,nullptr}
};
static PyModuleDef module={PyModuleDef_HEAD_INIT,"_native","PyRPMD C++17/OpenMP kernels",-1,methods,nullptr,nullptr,nullptr,nullptr};
PyMODINIT_FUNC PyInit__native(){
    PyObject* result=PyModule_Create(&module);
    if(!result)return nullptr;
    if(PyModule_AddIntConstant(result,"DRPMD_OUTCOMES_API",1)<0
            || PyModule_AddIntConstant(result,"BLOCK_ENERGY_CHECK_API",1)<0
            || PyModule_AddIntConstant(result,"BLOCK_DIAGNOSTICS_API",1)<0
            || PyModule_AddIntConstant(result,"BLOCK_STEP_ENERGIES_API",1)<0
            || PyModule_AddIntConstant(result,"MOMENTUM_REFRESH_API",1)<0
            || PyModule_AddIntConstant(result,"SAMPLING_FREE_API",1)<0
            || PyModule_AddIntConstant(result,"SAMPLING_BLOCK_API",1)<0
            || PyModule_AddIntConstant(result,"CENTROID_FRICTION_API",1)<0
            || PyModule_AddIntConstant(result,"FIXED_ATOMS_API",1)<0
            || PyModule_AddIntConstant(result,"NATIVE_HISTORY_BIAS_API",1)<0){
        Py_DECREF(result);return nullptr;
    }
    return result;
}
