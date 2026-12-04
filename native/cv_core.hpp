/* Shared native CV, bias and mass-metric mathematics. MIT; definitions follow
 * cv.py / bias.py and their retained notices. Both descriptor ABIs are lowered
 * once at construction; no Python calls occur in numerical evaluation.
 */
#ifndef PYRPMD_CV_CORE_HPP
#define PYRPMD_CV_CORE_HPP
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace native_cv {
using Vec=std::vector<double>;
namespace numeric {
struct Failure : std::runtime_error { using std::runtime_error::runtime_error; };
inline void ensure(bool ok, const char* text) { if (!ok) throw Failure(text); }
inline PyObject* field(PyObject* d, const char* k) {
    ensure(PyDict_Check(d), "native descriptor must be a dict");
    PyObject* x=PyDict_GetItemString(d,k);
    ensure(x!=nullptr, "incomplete native descriptor"); return x;
}
inline double number(PyObject* p) {
    double v=PyFloat_AsDouble(p); ensure(!PyErr_Occurred() && std::isfinite(v),"invalid native scalar"); return v;
}
inline std::vector<double> numbers(PyObject* p, size_t count) {
    ensure(PyList_Check(p)||PyTuple_Check(p), "native vector must be a list or tuple");
    ensure(static_cast<size_t>(PySequence_Size(p))==count,"native vector dimension mismatch");
    std::vector<double> v(count);
    for(size_t i=0;i<count;++i){ PyObject* x=PySequence_GetItem(p,i); if(!x)throw Failure("invalid vector");
        try {v[i]=number(x);} catch(...){Py_DECREF(x);throw;} Py_DECREF(x); }
    return v;
}
} // namespace numeric
namespace tagged {
struct PyRef {
    PyObject* p;
    explicit PyRef(PyObject* x): p(x) { if (!p) throw std::runtime_error("invalid native descriptor"); }
    ~PyRef() { Py_DECREF(p); }
    PyRef(const PyRef&) = delete;
};
static PyObject* field(PyObject* d, const char* name) {
    if (!PyDict_Check(d)) throw std::invalid_argument("native descriptor must be a dictionary");
    auto* v=PyDict_GetItemString(d,name);
    if (!v) throw std::invalid_argument(std::string("missing native field: ")+name);
    return v;
}
static double number(PyObject* v) {
    double x=PyFloat_AsDouble(v);
    if (PyErr_Occurred() || !std::isfinite(x)) throw std::invalid_argument("native parameter must be finite");
    return x;
}
static std::string text(PyObject* v) {
    if (!PyUnicode_Check(v)) throw std::invalid_argument("native tag must be a string");
    Py_ssize_t size=0;
    const char* s=PyUnicode_AsUTF8AndSize(v,&size);
    if (!s) throw std::invalid_argument("invalid native string");
    return std::string(s,static_cast<size_t>(size));
}
static Vec vector(PyObject* v, Py_ssize_t size=-1) {
    PyRef seq(PySequence_Fast(v,"expected a numeric sequence"));
    auto n=PySequence_Fast_GET_SIZE(seq.p);
    if (size>=0 && n!=size) throw std::invalid_argument("native parameter length mismatch");
    Vec out(n);
    for (Py_ssize_t i=0;i<n;++i) out[i]=number(PySequence_Fast_GET_ITEM(seq.p,i));
    return out;
}
static bool finite(const Vec& v) {
    return std::all_of(v.begin(),v.end(),[](double x){return std::isfinite(x);});
}
static std::vector<size_t> indices(PyObject* v, size_t natoms, Py_ssize_t expected=-1) {
    PyRef seq(PySequence_Fast(v,"expected an atom index sequence"));
    const auto count=PySequence_Fast_GET_SIZE(seq.p);
    if(expected>=0 && count!=expected)throw std::invalid_argument("native atom index count mismatch");
    std::vector<size_t> out(static_cast<size_t>(count));
    for(Py_ssize_t i=0;i<count;++i){
        PyObject* item=PySequence_Fast_GET_ITEM(seq.p,i);
        if(PyBool_Check(item) || !PyLong_Check(item))throw std::invalid_argument("native atom index must be an integer");
        const auto index=PyLong_AsSsize_t(item);
        if(PyErr_Occurred() || index<0 || static_cast<size_t>(index)>=natoms)
            throw std::invalid_argument("native atom index out of range");
        out[static_cast<size_t>(i)]=static_cast<size_t>(index);
    }
    return out;
}
} // namespace tagged
struct PeriodicCell {
    int k=0;
    bool skew=false;
    double basis[9]={};
    double sq_len[3]={};
    double orth[9]={};
    double tri[9]={};
    PeriodicCell()=default;
    explicit PeriodicCell(PyObject* obj) {
        if(!obj || obj==Py_None)return;
        using namespace tagged;
        auto b=vector(field(obj,"basis"));
        if(b.size()%3!=0 || b.size()>9)throw std::invalid_argument("invalid periodic cell basis");
        k=static_cast<int>(b.size()/3);
        if(k==0)return;
        auto sl=vector(field(obj,"squared_lengths"),k);
        for(int i=0;i<k;++i){
            if(!(sl[static_cast<size_t>(i)]>0.))throw std::invalid_argument("periodic basis length must be positive");
            sq_len[i]=sl[static_cast<size_t>(i)];
        }
        for(size_t i=0;i<b.size();++i)basis[i]=b[i];
        PyObject* tri_obj=PyDict_GetItemString(obj,"triangular");
        PyObject* orth_obj=PyDict_GetItemString(obj,"orthogonal");
        if(tri_obj && tri_obj!=Py_None){
            if(!orth_obj || orth_obj==Py_None)throw std::invalid_argument("skew periodic cell requires orthogonal matrix");
            auto o=vector(orth_obj,3*k);
            auto t=vector(tri_obj,k*k);
            for(int i=0;i<k;++i)if(t[static_cast<size_t>(i*k+i)]==0.)throw std::invalid_argument("singular periodic triangular factor");
            for(size_t i=0;i<o.size();++i)orth[i]=o[i];
            for(size_t i=0;i<t.size();++i)tri[i]=t[i];
            skew=true;
        }
    }
    void search_sphere(int level,double partial,const double target[3],double& best,
                       int64_t winner[3],int64_t trial[3],int& visits) const {
        if(++visits>100000)throw std::runtime_error("cell is too skew for a bounded minimum-image search");
        if(level<0){
            if(partial<best){
                best=partial;
                for(int i=0;i<k;++i)winner[i]=trial[i];
            }
            return;
        }
        double sum=0.;
        for(int j=level+1;j<k;++j)sum+=tri[level*k+j]*static_cast<double>(trial[j]);
        const double diag=tri[level*k+level];
        const double center=(target[level]-sum)/diag;
        const double tol=32.*std::numeric_limits<double>::epsilon()*std::max(1.,best);
        const double radius=std::sqrt(std::max(0.,best-partial+tol))/std::abs(diag);
        const double lo_d=std::ceil(center-radius),hi_d=std::floor(center+radius);
        constexpr double kMaxShift=static_cast<double>(std::numeric_limits<int64_t>::max()/4);
        if(!std::isfinite(lo_d)||!std::isfinite(hi_d)||hi_d-lo_d>100000.
                ||std::abs(lo_d)>kMaxShift||std::abs(hi_d)>kMaxShift)
            throw std::runtime_error("cell is too skew for a bounded minimum-image search");
        const int64_t lo=static_cast<int64_t>(lo_d),hi=static_cast<int64_t>(hi_d);
        if(hi<lo)return;
        const double mid_d=std::min(hi_d,std::max(lo_d,std::rint(center)));
        const int64_t mid=static_cast<int64_t>(mid_d);
        auto visit=[&](int64_t val){
            const double diff=diag*(static_cast<double>(val)-center);
            const double term=diff*diff;
            if(partial+term<=best+tol){
                trial[level]=val;
                search_sphere(level-1,partial+term,target,best,winner,trial,visits);
            }
        };
        visit(mid);
        int64_t left=mid-1,right=mid+1;
        while(left>=lo || right<=hi){
            if(left>=lo && (right>hi || std::abs(static_cast<double>(left)-center)<=std::abs(static_cast<double>(right)-center)))
                visit(left--);
            else
                visit(right++);
        }
    }
    void minimum_image(double v[3]) const {
        if(k==0)return;
        if(!skew){
            double coeff[3];
            for(int i=0;i<k;++i)
                coeff[i]=std::rint((v[0]*basis[3*i]+v[1]*basis[3*i+1]+v[2]*basis[3*i+2])/sq_len[i]);
            for(int i=0;i<k;++i){
                v[0]-=coeff[i]*basis[3*i];
                v[1]-=coeff[i]*basis[3*i+1];
                v[2]-=coeff[i]*basis[3*i+2];
            }
            return;
        }
        double target[3]={0.,0.,0.};
        for(int i=0;i<k;++i)
            target[i]=orth[i]*v[0]+orth[k+i]*v[1]+orth[2*k+i]*v[2];
        int64_t nearest[3]={0,0,0};
        const double max_shift=static_cast<double>(INT64_MAX/4);
        for(int level=k-1;level>=0;--level){
            double sum=0.;
            for(int j=level+1;j<k;++j)sum+=tri[level*k+j]*static_cast<double>(nearest[j]);
            const double center=(target[level]-sum)/tri[level*k+level];
            if(!std::isfinite(center) || std::abs(center)>max_shift)
                throw std::runtime_error("displacement is too large for a reliable periodic image");
            nearest[level]=static_cast<int64_t>(std::rint(center));
        }
        double reduced[3]={v[0],v[1],v[2]};
        for(int i=0;i<k;++i)for(int c=0;c<3;++c)
            reduced[c]-=static_cast<double>(nearest[i])*basis[3*i+c];
        double best=0.;
        for(int i=0;i<k;++i){
            target[i]=orth[i]*reduced[0]+orth[k+i]*reduced[1]+orth[2*k+i]*reduced[2];
            best+=target[i]*target[i];
        }
        int64_t winner[3]={0,0,0},trial[3]={0,0,0};
        int visits=0;
        search_sphere(k-1,0.,target,best,winner,trial,visits);
        for(int c=0;c<3;++c){
            double out=reduced[c];
            for(int i=0;i<k;++i)out-=static_cast<double>(winner[i])*basis[3*i+c];
            v[c]=out;
        }
    }
};
inline double dot3(const double a[3],const double b[3]) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline void cross3(const double a[3],const double b[3],double out[3]) {
    out[0]=a[1]*b[2]-a[2]*b[1];
    out[1]=a[2]*b[0]-a[0]*b[2];
    out[2]=a[0]*b[1]-a[1]*b[0];
}
struct Diff { double v=0.;Vec g;explicit Diff(size_t n):g(n,0.){} };
struct Norm { double factor; std::vector<double> weights; };
struct NormHVP { std::array<double,3> unit; double radius; };
struct Primitive {
    double constant; std::vector<double> linear; std::vector<Norm> norms; size_t n, d;
    explicit Primitive(size_t nat,double c=0.):constant(c),linear(3*nat,0.),n(nat),d(3*nat) {}
    Primitive(PyObject* obj,size_t nat):n(nat),d(3*nat) {
        using namespace numeric;
        constant=number(field(obj,"constant")); linear=numbers(field(obj,"linear"),d);
        PyObject* terms=field(obj,"norms"); ensure(PyList_Check(terms),"norms must be a list");
        for(Py_ssize_t i=0;i<PyList_Size(terms);++i){PyObject* t=PyList_GetItem(terms,i);
            norms.push_back({number(field(t,"factor")),numbers(field(t,"weights"),n)});}
    }
    template<bool Numeric> double eval(const double* x,double* g=nullptr,std::vector<NormHVP>* prepared=nullptr) const {
        double value=constant;
        if(g)std::copy(linear.begin(),linear.end(),g);
        for(size_t j=0;j<d;++j)value+=linear[j]*x[j];
        for(size_t j=0;j<norms.size();++j){
            const auto& term=norms[j];
            double v[3]={0,0,0};
            for(size_t a=0;a<n;++a)for(size_t c=0;c<3;++c)v[c]+=term.weights[a]*x[3*a+c];
            const double r=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
            // The numeric ABI validates inactive candidates too; the tagged ABI
            // historically validates only the selected derivative's distances.
            if constexpr(Numeric) numeric::ensure(r>=1.e-12 && std::isfinite(r),"CV distance undefined at coincident atoms");
            else if(g || prepared) numeric::ensure(r>=1.e-12,"CV derivative undefined at zero distance");
            value+=term.factor*r;
            double u[3]={v[0]/r,v[1]/r,v[2]/r};
            if(g)for(size_t a=0;a<n;++a)for(size_t c=0;c<3;++c)g[3*a+c]+=term.factor*term.weights[a]*u[c];
            if(prepared)(*prepared)[j]={{u[0],u[1],u[2]},r};
        }
        return value;
    }
    // Apply the curvature prepared by eval once the metric direction is known.
    void hvp(const double* direction,double* hv,const std::vector<NormHVP>& prepared) const {
        std::fill(hv,hv+d,0.);
        for(size_t j=0;j<norms.size();++j){
            const auto& term=norms[j];const auto& h=prepared[j];double tangent[3]={0,0,0};
            for(size_t a=0;a<n;++a)for(size_t c=0;c<3;++c)tangent[c]+=term.weights[a]*direction[3*a+c];
            const double radial=h.unit[0]*tangent[0]+h.unit[1]*tangent[1]+h.unit[2]*tangent[2];
            for(size_t c=0;c<3;++c)tangent[c]=(tangent[c]-h.unit[c]*radial)/h.radius;
            for(size_t a=0;a<n;++a)for(size_t c=0;c<3;++c)hv[3*a+c]+=term.factor*term.weights[a]*tangent[c];
        }
    }
};
template<bool Numeric> struct Coordinate {
    int kind; size_t d, npairs=0; double xi=0;
    std::unique_ptr<Primitive> simple, entry;
    std::vector<Primitive> candidates;
    bool bead_average=false,regular_branch_only=false;
    PeriodicCell cell;
    std::array<size_t,4> atoms={0,0,0,0};
    double coord_scale=1.,coord_constant=0.;
    std::vector<size_t> zero_atoms;
    Vec fixed_ref;
    struct AngleState { double u[3],w[3],ga[3],gc[3],rx,ry,cosine,sine; };
    mutable std::vector<double> g0,g1,hv0,hv1,ring_grad,x_scratch,bead_angles;
    mutable std::vector<NormHVP> geometry0,geometry1;
    mutable AngleState angle_state{};
    struct MetricState { size_t which=0;double a=0,b=0; };
    Coordinate(PyObject* obj,size_t size):d(Numeric?3*size:size) {
        const size_t n=d/3;
        if(PyDict_Check(obj)) {
            auto* guard=PyDict_GetItemString(obj,"regular_branch_only");
            if(guard)regular_branch_only=PyObject_IsTrue(guard)==1;
        }
        if constexpr(Numeric) {
            using namespace numeric;
            kind=static_cast<int>(number(field(obj,"kind")));
            ensure(kind>=0&&kind<=2,"unsupported native CV kind");
            if(kind==0)simple=std::make_unique<Primitive>(field(obj,"primitive"),n);
            else {
                entry=std::make_unique<Primitive>(field(obj,"entry"),n);
                PyObject* paths=field(obj,"paths");ensure(PyList_Check(paths)&&PyList_Size(paths)>0,"empty rate paths");
                for(Py_ssize_t p=0;p<PyList_Size(paths);++p){PyObject* row=PyList_GetItem(paths,p);
                    ensure(PyList_Check(row)&&PyList_Size(row)>0,"empty rate bond pairs");
                    if(p==0)npairs=PyList_Size(row);
                    ensure(static_cast<size_t>(PyList_Size(row))==npairs,"unequal rate bond rows");
                    for(size_t j=0;j<npairs;++j)candidates.emplace_back(PyList_GetItem(row,j),n);
                }
                if(kind==2)xi=number(field(obj,"xi"));
            }
        } else {
            using namespace tagged;
            auto tag=text(field(obj,"kind")),estimator=text(field(obj,"estimator"));
            if(estimator!="centroid" && estimator!="bead_average")throw std::invalid_argument("unknown native CV estimator");
            bead_average=estimator=="bead_average";
            if(auto* scale_obj=PyDict_GetItemString(obj,"scale"))coord_scale=number(scale_obj);
            if(auto* const_obj=PyDict_GetItemString(obj,"constant"))coord_constant=number(const_obj);
            if(auto* zero_obj=PyDict_GetItemString(obj,"zero_atoms"))
                zero_atoms=indices(zero_obj,n);
            if(auto* fpos_obj=PyDict_GetItemString(obj,"fixed_positions")){
                fixed_ref=vector(fpos_obj,static_cast<Py_ssize_t>(d));
                x_scratch.resize(d);
            }
            if(tag=="surface" || tag=="rate") {
                kind=tag=="surface"?2:1;
                if(bead_average)throw std::invalid_argument(tag=="rate"?"rate CV must use centroid":"surface must use centroid");
                if(kind==2) {
                    Coordinate coordinate(field(obj,"coordinate"),d);
                    if(coordinate.kind!=1)throw std::invalid_argument("surface requires rate CV");
                    entry=std::move(coordinate.entry);candidates=std::move(coordinate.candidates);npairs=coordinate.npairs;
                    xi=number(field(obj,"xi"));
                } else {
                    auto weights=vector(field(obj,"weights"),n);
                    entry=std::make_unique<Primitive>(n,number(field(obj,"rinf")));
                    entry->norms.push_back({-1.,std::move(weights)});
                    PyRef rows(PySequence_Fast(field(obj,"paths"),"paths must be sequences"));
                    for(Py_ssize_t p=0;p<PySequence_Fast_GET_SIZE(rows.p);++p) {
                        PyRef row(PySequence_Fast(PySequence_Fast_GET_ITEM(rows.p,p),"pairs must be sequences"));
                        auto count=PySequence_Fast_GET_SIZE(row.p);
                        if(!count || (p && static_cast<size_t>(count)!=npairs))throw std::invalid_argument("invalid native rate paths");
                        npairs=count;
                        for(Py_ssize_t j=0;j<count;++j){auto* pair=PySequence_Fast_GET_ITEM(row.p,j);
                            auto forming=vector(field(pair,"forming"),n),breaking=vector(field(pair,"breaking"),n);
                            candidates.emplace_back(n,number(field(pair,"reference")));
                            candidates.back().norms={{-1.,std::move(forming)},{1.,std::move(breaking)}};
                        }
                    }
                    if(candidates.empty())throw std::invalid_argument("empty native rate paths");
                }
            } else if(tag=="periodic_norm") {
                kind=3;
                auto ids=indices(field(obj,"atoms"),n,2);
                if(ids[0]==ids[1])throw std::invalid_argument("periodic distance atoms must be distinct");
                atoms={ids[0],ids[1],0,0};
                cell=PeriodicCell(PyDict_GetItemString(obj,"cell"));
                geometry0.resize(1);
            } else if(tag=="periodic_difference") {
                kind=4;
                auto ids=indices(field(obj,"bonds"),n,4);
                if(ids[0]==ids[1] || ids[2]==ids[3])throw std::invalid_argument("periodic bond difference atoms must be distinct");
                atoms={ids[0],ids[1],ids[2],ids[3]};
                cell=PeriodicCell(PyDict_GetItemString(obj,"cell"));
                geometry0.resize(2);
            } else if(tag=="angle") {
                kind=5;
                auto ids=indices(field(obj,"atoms"),n,3);
                if(ids[0]==ids[1] || ids[0]==ids[2] || ids[1]==ids[2])
                    throw std::invalid_argument("angle needs three distinct atoms");
                atoms={ids[0],ids[1],ids[2],0};
                cell=PeriodicCell(PyDict_GetItemString(obj,"cell"));
            } else if(tag=="dihedral") {
                kind=6;
                auto ids=indices(field(obj,"atoms"),n,4);
                for(size_t i=0;i<4;++i)for(size_t j=i+1;j<4;++j)
                    if(ids[i]==ids[j])throw std::invalid_argument("dihedral needs four distinct atoms");
                atoms={ids[0],ids[1],ids[2],ids[3]};
                cell=PeriodicCell(PyDict_GetItemString(obj,"cell"));
            } else {
                kind=0;
                simple=std::make_unique<Primitive>(n);
                if(tag=="linear"){
                    simple->linear=vector(field(obj,"weights"),d);
                    for(size_t i=0;i<d;++i)simple->linear[i]*=coord_scale;
                    for(size_t a:zero_atoms)for(int c=0;c<3;++c)simple->linear[3*a+c]=0.;
                    simple->constant=coord_constant;
                    coord_scale=1.;coord_constant=0.;
                }
                else if(tag=="norm" || tag=="difference") {
                    simple->norms.push_back({1.,vector(field(obj,"weights"),n)});
                    if(tag=="difference")simple->norms.push_back({-1.,vector(field(obj,"other"),n)});
                } else throw std::invalid_argument("unknown native CV kind");
            }
            ring_grad.resize(d);
        }
        if(kind==0)geometry0.resize(simple->norms.size());
        else if(kind==1 || kind==2) {
            g0.resize(d);g1.resize(d);hv0.resize(d);hv1.resize(d);geometry0.resize(entry->norms.size());
            for(const auto& candidate:candidates)geometry1.resize(std::max(geometry1.size(),candidate.norms.size()));
        }
    }
    double eval_raw(const double* x,double* g=nullptr,MetricState* prepared=nullptr) const {
        if(kind==0)return simple->eval<Numeric>(x,g,prepared?&geometry0:nullptr);
        if(kind==3){
            const size_t a=atoms[0],b=atoms[1];
            double v[3]={x[3*a]-x[3*b],x[3*a+1]-x[3*b+1],x[3*a+2]-x[3*b+2]};
            cell.minimum_image(v);
            const double r=std::sqrt(dot3(v,v));
            numeric::ensure(r>=1.e-12 && std::isfinite(r),"CV derivative undefined at zero distance");
            const double u[3]={v[0]/r,v[1]/r,v[2]/r};
            if(g){
                std::fill(g,g+d,0.);
                for(int c=0;c<3;++c){g[3*a+c]=u[c];g[3*b+c]=-u[c];}
            }
            if(prepared)geometry0[0]={{u[0],u[1],u[2]},r};
            return r;
        }
        if(kind==4){
            const size_t a0=atoms[0],b0=atoms[1],a1=atoms[2],b1=atoms[3];
            double v0[3]={x[3*a0]-x[3*b0],x[3*a0+1]-x[3*b0+1],x[3*a0+2]-x[3*b0+2]};
            double v1[3]={x[3*a1]-x[3*b1],x[3*a1+1]-x[3*b1+1],x[3*a1+2]-x[3*b1+2]};
            cell.minimum_image(v0);cell.minimum_image(v1);
            const double r0=std::sqrt(dot3(v0,v0)),r1=std::sqrt(dot3(v1,v1));
            numeric::ensure(r0>=1.e-12 && r1>=1.e-12 && std::isfinite(r0) && std::isfinite(r1),
                            "CV derivative undefined at zero distance");
            const double u0[3]={v0[0]/r0,v0[1]/r0,v0[2]/r0};
            const double u1[3]={v1[0]/r1,v1[1]/r1,v1[2]/r1};
            if(g){
                std::fill(g,g+d,0.);
                for(int c=0;c<3;++c){
                    g[3*a0+c]+=u0[c];g[3*b0+c]-=u0[c];
                    g[3*a1+c]-=u1[c];g[3*b1+c]+=u1[c];
                }
            }
            if(prepared){
                geometry0[0]={{u0[0],u0[1],u0[2]},r0};
                geometry0[1]={{u1[0],u1[1],u1[2]},r1};
            }
            return r0-r1;
        }
        if(kind==5){
            const size_t a=atoms[0],b=atoms[1],c_idx=atoms[2];
            double xv[3]={x[3*a]-x[3*b],x[3*a+1]-x[3*b+1],x[3*a+2]-x[3*b+2]};
            double yv[3]={x[3*c_idx]-x[3*b],x[3*c_idx+1]-x[3*b+1],x[3*c_idx+2]-x[3*b+2]};
            cell.minimum_image(xv);cell.minimum_image(yv);
            const double rx=std::sqrt(dot3(xv,xv)),ry=std::sqrt(dot3(yv,yv));
            numeric::ensure(std::isfinite(rx) && std::isfinite(ry) && rx>=1.e-12 && ry>=1.e-12,
                            "angle derivative is undefined for coincident atoms");
            const double u[3]={xv[0]/rx,xv[1]/rx,xv[2]/rx};
            const double w[3]={yv[0]/ry,yv[1]/ry,yv[2]/ry};
            const double cosine=std::clamp(dot3(u,w),-1.,1.);
            const double sine=std::sqrt(std::max(0.,1.-cosine*cosine));
            numeric::ensure(std::isfinite(sine) && sine>=1.e-10,"angle derivative is undefined at a linear geometry");
            double ga[3],gc[3];
            for(int k=0;k<3;++k){
                ga[k]=(cosine*u[k]-w[k])/(rx*sine);
                gc[k]=(cosine*w[k]-u[k])/(ry*sine);
            }
            if(g){
                std::fill(g,g+d,0.);
                for(int k=0;k<3;++k){
                    g[3*a+k]=ga[k];
                    g[3*c_idx+k]=gc[k];
                    g[3*b+k]=-ga[k]-gc[k];
                }
            }
            if(prepared){
                for(int k=0;k<3;++k){
                    angle_state.u[k]=u[k];angle_state.w[k]=w[k];
                    angle_state.ga[k]=ga[k];angle_state.gc[k]=gc[k];
                }
                angle_state.rx=rx;angle_state.ry=ry;angle_state.cosine=cosine;angle_state.sine=sine;
            }
            return std::acos(cosine);
        }
        if(kind==6){
            const size_t a=atoms[0],b=atoms[1],c_idx=atoms[2],d_idx=atoms[3];
            double b0[3]={x[3*a]-x[3*b],x[3*a+1]-x[3*b+1],x[3*a+2]-x[3*b+2]};
            double b1[3]={x[3*c_idx]-x[3*b],x[3*c_idx+1]-x[3*b+1],x[3*c_idx+2]-x[3*b+2]};
            double b2[3]={x[3*d_idx]-x[3*c_idx],x[3*d_idx+1]-x[3*c_idx+1],x[3*d_idx+2]-x[3*c_idx+2]};
            cell.minimum_image(b0);cell.minimum_image(b1);cell.minimum_image(b2);
            const double len=std::sqrt(dot3(b1,b1));
            numeric::ensure(len>=1.e-12 && std::isfinite(len),"dihedral central bond has zero length");
            const double u[3]={b1[0]/len,b1[1]/len,b1[2]/len};
            const double av=dot3(b0,u),aw=dot3(b2,u);
            const double v[3]={b0[0]-av*u[0],b0[1]-av*u[1],b0[2]-av*u[2]};
            const double w[3]={b2[0]-aw*u[0],b2[1]-aw*u[1],b2[2]-aw*u[2]};
            const double nv=std::sqrt(dot3(v,v)),nw=std::sqrt(dot3(w,w));
            numeric::ensure(std::isfinite(nv) && std::isfinite(nw) && nv>=1.e-12 && nw>=1.e-12,
                            "dihedral is undefined for collinear bonds");
            double uv[3];cross3(u,v,uv);
            const double cx=dot3(v,w),cy=dot3(uv,w);
            numeric::ensure(std::isfinite(cx) && std::isfinite(cy),"dihedral coordinates are not finite");
            if(g){
                const double norm2=cx*cx+cy*cy;
                numeric::ensure(std::isfinite(norm2) && norm2>0.,"dihedral gradient overflow/singularity");
                const double dx=-cy/norm2,dy=cx/norm2;
                double wu[3],vw[3];cross3(w,u,wu);cross3(v,w,vw);
                double gv[3],gw[3],gu[3];
                for(int k=0;k<3;++k){
                    gv[k]=dx*w[k]+dy*wu[k];
                    gw[k]=dx*v[k]+dy*uv[k];
                }
                const double gvu=dot3(gv,u),gwu=dot3(gw,u);
                for(int k=0;k<3;++k)
                    gu[k]=dy*vw[k]-(av*gv[k]+gvu*b0[k])-(aw*gw[k]+gwu*b2[k]);
                const double guu=dot3(gu,u);
                double gb0[3],gb1[3],gb2[3];
                for(int k=0;k<3;++k){
                    gb0[k]=gv[k]-gvu*u[k];
                    gb2[k]=gw[k]-gwu*u[k];
                    gb1[k]=(gu[k]-guu*u[k])/len;
                }
                std::fill(g,g+d,0.);
                for(int k=0;k<3;++k){
                    g[3*a+k]=gb0[k];
                    g[3*b+k]=-gb0[k]-gb1[k];
                    g[3*c_idx+k]=gb1[k]-gb2[k];
                    g[3*d_idx+k]=gb2[k];
                }
            }
            return std::atan2(cy,cx);
        }
        double selected=std::numeric_limits<double>::infinity(); size_t which=0;
        // min over paired bonds of max over equivalent TSs; ties choose first.
        for(size_t j=0;j<npairs;++j){double largest=-std::numeric_limits<double>::infinity();size_t arg=j;
            for(size_t k=j;k<candidates.size();k+=npairs){double s=candidates[k].template eval<Numeric>(x);
                if(s>largest){largest=s;arg=k;}}
            if(largest<selected){selected=largest;which=arg;}}
        const bool derivative=g || prepared;
        const double a=entry->eval<Numeric>(x,derivative?g0.data():nullptr,prepared?&geometry0:nullptr);
        const double s=candidates[which].template eval<Numeric>(x,derivative?g1.data():nullptr,prepared?&geometry1:nullptr);
        if(prepared)*prepared={which,a,a-s};
        if(kind==2){
            if(g)for(size_t j=0;j<d;++j)g[j]=(1.-xi)*g0[j]+xi*g1[j];
            return (1.-xi)*a+xi*s;
        }
        const double b=a-s;
        numeric::ensure(!regular_branch_only || b>1.e-10,"RPMDrate umbrella left the regular branch: s0-s1<=0");
        numeric::ensure(Numeric?std::abs(b)>=1.e-10:!(std::abs(b)<1.e-10),"RPMDrate xi is singular where s0=s1");
        if(g)for(size_t j=0;j<d;++j)g[j]=g0[j]/b-a*(g0[j]-g1[j])/(b*b);
        return a/b;
    }
    double eval(const double* x,double* g=nullptr,MetricState* prepared=nullptr) const {
        const double* xin=x;
        if(!fixed_ref.empty() && !zero_atoms.empty()){
            std::copy(x,x+d,x_scratch.begin());
            for(size_t a:zero_atoms)for(int c=0;c<3;++c)x_scratch[3*a+c]=fixed_ref[3*a+c];
            xin=x_scratch.data();
        }
        double value=eval_raw(xin,g,prepared);
        if(g && !zero_atoms.empty())
            for(size_t a:zero_atoms)for(int c=0;c<3;++c)g[3*a+c]=0.;
        if(coord_scale!=1.){
            value*=coord_scale;
            if(g)for(size_t i=0;i<d;++i)g[i]*=coord_scale;
        }
        return value+coord_constant;
    }
    // Ring Jacobians retain division by P before the tagged umbrella applies P.
    // Scratch belongs to this descriptor, never to a global or checkpoint state.
    double ring_into(const double* q,const double* centroid,size_t beads,double* g) const {
        if(kind==6 && bead_average){
            bead_angles.resize(beads);
            double sine=0.,cosine=0.;
            for(size_t b=0;b<beads;++b){
                const double* xb=q+b*d;
                if(!fixed_ref.empty() && !zero_atoms.empty()){
                    std::copy(xb,xb+d,x_scratch.begin());
                    for(size_t a:zero_atoms)for(int c=0;c<3;++c)x_scratch[3*a+c]=fixed_ref[3*a+c];
                    xb=x_scratch.data();
                }
                const double angle=eval_raw(xb,g+b*d,nullptr);
                bead_angles[b]=angle;
                sine+=std::sin(angle);cosine+=std::cos(angle);
            }
            sine/=static_cast<double>(beads);cosine/=static_cast<double>(beads);
            const double resultant=sine*sine+cosine*cosine;
            numeric::ensure(resultant>=1.e-24,"bead-average dihedral has an undefined circular mean");
            for(size_t b=0;b<beads;++b){
                const double factor=coord_scale*(cosine*std::cos(bead_angles[b])+sine*std::sin(bead_angles[b]))/(static_cast<double>(beads)*resultant);
                double* row=g+b*d;
                for(size_t i=0;i<d;++i)row[i]*=factor;
                for(size_t a:zero_atoms)for(int c=0;c<3;++c)row[3*a+c]=0.;
            }
            return coord_scale*std::atan2(sine,cosine)+coord_constant;
        }
        double value=0.;
        if(!bead_average){value=eval(centroid,ring_grad.data());
            for(size_t b=0;b<beads;++b)for(size_t i=0;i<d;++i)g[b*d+i]=ring_grad[i]/beads;
        } else for(size_t b=0;b<beads;++b){value+=eval(q+b*d,ring_grad.data())/beads;
            for(size_t i=0;i<d;++i)g[b*d+i]=ring_grad[i]/beads;}
        return value;
    }
    Diff ring(const Vec& q,const Vec& centroid,size_t beads) const {
        Diff out(q.size());out.v=ring_into(q.data(),centroid.data(),beads,out.g.data());return out;
    }
    // The value of ring_into, with its derivative validation, without
    // materializing the [P,N,3] ring Jacobian.
    double observe(const double* q,const double* centroid,size_t beads) const {
        if(kind==6 && bead_average){
            double sine=0.,cosine=0.;
            for(size_t b=0;b<beads;++b){
                const double* xb=q+b*d;
                if(!fixed_ref.empty() && !zero_atoms.empty()){
                    std::copy(xb,xb+d,x_scratch.begin());
                    for(size_t a:zero_atoms)for(int c=0;c<3;++c)x_scratch[3*a+c]=fixed_ref[3*a+c];
                    xb=x_scratch.data();
                }
                const double angle=eval_raw(xb,ring_grad.data(),nullptr);
                sine+=std::sin(angle);cosine+=std::cos(angle);
            }
            sine/=static_cast<double>(beads);cosine/=static_cast<double>(beads);
            const double resultant=sine*sine+cosine*cosine;
            numeric::ensure(resultant>=1.e-24,"bead-average dihedral has an undefined circular mean");
            return coord_scale*std::atan2(sine,cosine)+coord_constant;
        }
        if(!bead_average)return eval(centroid,ring_grad.data());
        double value=0.;
        for(size_t b=0;b<beads;++b)value+=eval(q+b*d,ring_grad.data())/beads;
        return value;
    }
    double metric(const double* x,double* g,double* direction,double* hv,const std::vector<double>& mass,double* value=nullptr) const {
        MetricState prepared;const double v=eval(x,g,&prepared);if(value)*value=v;
        double z=0.;for(size_t j=0;j<d;++j){z+=g[j]*g[j]/mass[j/3];direction[j]=g[j]/mass[j/3];}
        numeric::ensure(z>1.e-30&&std::isfinite(z),Numeric?"rate coordinate has invalid mass metric":"rate coordinate has zero/invalid mass metric");
        if(kind==0){simple->hvp(direction,hv,geometry0);}
        else if(kind==3){
            std::fill(hv,hv+d,0.);
            const size_t a=atoms[0],b=atoms[1];
            const auto& h=geometry0[0];
            double t[3]={direction[3*a]-direction[3*b],direction[3*a+1]-direction[3*b+1],direction[3*a+2]-direction[3*b+2]};
            const double radial=h.unit[0]*t[0]+h.unit[1]*t[1]+h.unit[2]*t[2];
            for(int c=0;c<3;++c){const double p=(t[c]-h.unit[c]*radial)/h.radius;hv[3*a+c]=p;hv[3*b+c]=-p;}
        } else if(kind==4){
            std::fill(hv,hv+d,0.);
            const size_t a0=atoms[0],b0=atoms[1],a1=atoms[2],b1=atoms[3];
            const auto& h0=geometry0[0];const auto& h1=geometry0[1];
            double t0[3]={direction[3*a0]-direction[3*b0],direction[3*a0+1]-direction[3*b0+1],direction[3*a0+2]-direction[3*b0+2]};
            double t1[3]={direction[3*a1]-direction[3*b1],direction[3*a1+1]-direction[3*b1+1],direction[3*a1+2]-direction[3*b1+2]};
            const double r0=h0.unit[0]*t0[0]+h0.unit[1]*t0[1]+h0.unit[2]*t0[2];
            const double r1=h1.unit[0]*t1[0]+h1.unit[1]*t1[1]+h1.unit[2]*t1[2];
            for(int c=0;c<3;++c){
                const double p0=(t0[c]-h0.unit[c]*r0)/h0.radius;
                const double p1=(t1[c]-h1.unit[c]*r1)/h1.radius;
                hv[3*a0+c]+=p0;hv[3*b0+c]-=p0;hv[3*a1+c]-=p1;hv[3*b1+c]+=p1;
            }
        } else if(kind==5){
            std::fill(hv,hv+d,0.);
            const size_t a=atoms[0],b=atoms[1],c_idx=atoms[2];
            const auto& s=angle_state;
            double dx[3]={direction[3*a]-direction[3*b],direction[3*a+1]-direction[3*b+1],direction[3*a+2]-direction[3*b+2]};
            double dy[3]={direction[3*c_idx]-direction[3*b],direction[3*c_idx+1]-direction[3*b+1],direction[3*c_idx+2]-direction[3*b+2]};
            const double drx=dot3(s.u,dx),dry=dot3(s.w,dy);
            double du[3],dw[3];
            for(int k=0;k<3;++k){du[k]=(dx[k]-s.u[k]*drx)/s.rx;dw[k]=(dy[k]-s.w[k]*dry)/s.ry;}
            const double dcos=dot3(du,s.w)+dot3(s.u,dw);
            const double dsin=-s.cosine*dcos/s.sine;
            for(int k=0;k<3;++k){
                const double hva=(dcos*s.u[k]+s.cosine*du[k]-dw[k])/(s.rx*s.sine)-s.ga[k]*(drx/s.rx+dsin/s.sine);
                const double hvc=(dcos*s.w[k]+s.cosine*dw[k]-du[k])/(s.ry*s.sine)-s.gc[k]*(dry/s.ry+dsin/s.sine);
                hv[3*a+k]=hva;hv[3*c_idx+k]=hvc;hv[3*b+k]=-hva-hvc;
            }
        } else if(kind==6){
            throw std::invalid_argument("dihedral has no analytic native Hessian-vector product");
        } else {
            entry->hvp(direction,hv0.data(),geometry0);
            candidates[prepared.which].hvp(direction,hv1.data(),geometry1);
            if(kind==2){for(size_t j=0;j<d;++j)hv[j]=(1.-xi)*hv0[j]+xi*hv1[j];}
            else {
                const double a=prepared.a,b=prepared.b;double da=0.,db=0.;
                for(size_t j=0;j<d;++j){da+=g0[j]*direction[j];db+=(g0[j]-g1[j])*direction[j];}
                for(size_t i=0;i<d;++i){
                    const double gi=g0[i]-g1[i];
                    hv[i]=hv0[i]/b-(g0[i]*db+gi*da+a*(hv0[i]-hv1[i]))/(b*b)+2.*a*gi*db/(b*b*b);
                }
            }
        }
        if(!zero_atoms.empty())
            for(size_t a:zero_atoms)for(int c=0;c<3;++c)hv[3*a+c]=0.;
        if(coord_scale!=1.)
            for(size_t i=0;i<d;++i)hv[i]*=coord_scale;
        return z;
    }
};

// Only the legacy return/argument shapes differ at the integration boundary.
struct BlockCV : Coordinate<false> {
    using Coordinate::Coordinate;
    Diff eval(const double* q) const {Diff out(d);out.v=Coordinate::eval(q,out.g.data());return out;}
};

template<bool Numeric> struct Bias {
    int kind;size_t d;double beta=1.;
    std::vector<Coordinate<Numeric>> cv;
    Vec center,K,periods;
    double kappa=0.,lower=0.,upper=0.;bool has_lower=false,has_upper=false;
    size_t hill_count=0;
    Vec hill_centers,hill_heights,hill_sigma;
    std::vector<size_t> grid_bins,grid_nodes;
    Vec grid_ranges,grid_values;
    mutable Vec grad,hvp,direction,delta,row_scale,hill_factors,hill_derivatives,hill_gradient;
    mutable std::vector<size_t> grid_left;
    mutable Vec grid_fraction,grid_basis,grid_dbasis,grid_gradient;
    static bool truth(PyObject* obj) {
        int value=PyObject_IsTrue(obj);
        if(value<0)throw std::invalid_argument("native boolean field is invalid");
        return value!=0;
    }
    static double wrap(double value,double period) {
        double shifted=std::fmod(value+.5*period,period);
        if(shifted<0.)shifted+=period;
        return shifted-.5*period;
    }
    static void gaussian(double delta,double sigma,double period,double& value,double& derivative) {
        if(period<=0.){
            value=std::exp(-.5*(delta/sigma)*(delta/sigma));
            derivative=-delta/(sigma*sigma)*value;return;
        }
        const double wrapped=wrap(delta,period),ratio=sigma/period;
        if(ratio>=.2){
            const double pi=3.1415926535897932384626433832795;
            const int count=std::max(1,static_cast<int>(std::ceil(std::sqrt(72.)/(2.*pi*ratio))));
            double norm=1.,sum=1.,dsum=0.;
            for(int mode=1;mode<=count;++mode){
                const double coeff=std::exp(-.5*std::pow(2.*pi*ratio*mode,2));
                const double phase=wrapped*(2.*pi/period)*mode;
                norm+=2.*coeff;sum+=2.*coeff*std::cos(phase);
                dsum-=2.*coeff*mode*std::sin(phase)*(2.*pi/period);
            }
            value=sum/norm;derivative=dsum/norm;return;
        }
        const int count=static_cast<int>(std::ceil(8.5*ratio))+1;
        const double inverse_sigma=1./sigma;
        double norm=0.,sum=0.,dsum=0.;
        for(int image=-count;image<=count;++image){
            const double shift=wrapped+static_cast<double>(image)*period;
            const double term=std::exp(-.5*(shift*inverse_sigma)*(shift*inverse_sigma));
            const double image_shift=static_cast<double>(image)*period;
            norm+=std::exp(-.5*(image_shift*inverse_sigma)*(image_shift*inverse_sigma));
            sum+=term;dsum-=shift*inverse_sigma*inverse_sigma*term;
        }
        value=sum/norm;derivative=dsum/norm;
    }
    Bias(PyObject* obj,size_t size):d(Numeric?3*size:size) {
        if constexpr(Numeric) {
            using namespace numeric;
            kind=static_cast<int>(number(field(obj,"kind")));ensure(kind==0||kind==1,"unsupported bias");
            auto* specs=field(obj,"cvs");ensure(PyList_Check(specs)&&PyList_Size(specs)>0,"empty bias CVs");
            for(Py_ssize_t i=0;i<PyList_Size(specs);++i)cv.emplace_back(PyList_GetItem(specs,i),size);
            if(kind==0){center=numbers(field(obj,"center"),cv.size());K=numbers(field(obj,"stiffness"),cv.size()*cv.size());}
            else {ensure(cv.size()==1,"metric needs one CV");beta=number(field(obj,"beta"));ensure(beta>0,"invalid metric beta");}
        } else {
            using namespace tagged;
            auto tag=text(field(obj,"kind"));
            if(tag=="umbrella")kind=0;
            else if(tag=="flux")kind=1;
            else if(tag=="wall")kind=2;
            else if(tag=="hills")kind=3;
            else if(tag=="grid")kind=4;
            else throw std::invalid_argument("unsupported native bias");
            PyRef specs(PySequence_Fast(field(obj,"cvs"),"CVs must be a sequence"));
            for(Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(specs.p);++i)cv.emplace_back(PySequence_Fast_GET_ITEM(specs.p,i),size);
            if(kind==0){center=vector(field(obj,"center"),cv.size());K=vector(field(obj,"stiffness"),cv.size()*cv.size());periods=vector(field(obj,"periods"),cv.size());}
            else if(kind==1){if(cv.size()!=1 || cv[0].bead_average)throw std::invalid_argument("invalid native bias");}
            if(kind==2){
                if(cv.size()!=1)throw std::invalid_argument("wall bias needs one CV");
                kappa=number(field(obj,"kappa"));has_lower=truth(field(obj,"has_lower"));has_upper=truth(field(obj,"has_upper"));
                lower=number(field(obj,"lower"));upper=number(field(obj,"upper"));
                if(!(kappa>0.)||(!has_lower&&!has_upper)||(has_lower&&has_upper&&lower>=upper))throw std::invalid_argument("invalid wall bias");
            } else if(kind==3){
                if(cv.empty())throw std::invalid_argument("history bias needs at least one CV");
                hill_sigma=vector(field(obj,"sigma"),cv.size());periods=vector(field(obj,"periods"),cv.size());
                for(double width:hill_sigma)if(!(width>0.))throw std::invalid_argument("invalid hill width");
                for(double period:periods)if(period<0.)throw std::invalid_argument("invalid hill period");
                PyRef centers(PySequence_Fast(field(obj,"centers"),"hill centers must be a sequence"));
                PyRef heights(PySequence_Fast(field(obj,"heights"),"hill heights must be a sequence"));
                hill_count=static_cast<size_t>(PySequence_Fast_GET_SIZE(centers.p));
                if(PySequence_Fast_GET_SIZE(heights.p)!=static_cast<Py_ssize_t>(hill_count))throw std::invalid_argument("hill count mismatch");
                hill_centers.reserve(hill_count*cv.size());
                for(Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(centers.p);++i){
                    auto row=vector(PySequence_Fast_GET_ITEM(centers.p,i),cv.size());hill_centers.insert(hill_centers.end(),row.begin(),row.end());
                }
                hill_heights.resize(hill_count);
                for(size_t i=0;i<hill_count;++i){hill_heights[i]=number(PySequence_Fast_GET_ITEM(heights.p,static_cast<Py_ssize_t>(i)));if(hill_heights[i]<0.)throw std::invalid_argument("invalid hill height");}
            } else if(kind==4){
                if(cv.size()<1||cv.size()>2)throw std::invalid_argument("grid bias needs one or two CVs");
                if(text(field(obj,"grid_algorithm"))!="tensor_hermite_v1")throw std::invalid_argument("unsupported grid algorithm");
                periods=vector(field(obj,"periods"),cv.size());
                for(double period:periods)if(period<0.)throw std::invalid_argument("invalid grid period");
                PyRef ranges(PySequence_Fast(field(obj,"grid_ranges"),"grid ranges must be a sequence"));
                if(PySequence_Fast_GET_SIZE(ranges.p)!=static_cast<Py_ssize_t>(cv.size()))throw std::invalid_argument("grid range dimension mismatch");
                grid_ranges.reserve(2*cv.size());
                for(Py_ssize_t i=0;i<PySequence_Fast_GET_SIZE(ranges.p);++i){
                    auto row=vector(PySequence_Fast_GET_ITEM(ranges.p,i),2);if(!(row[1]>row[0]))throw std::invalid_argument("invalid grid range");grid_ranges.insert(grid_ranges.end(),row.begin(),row.end());
                }
                auto bins=vector(field(obj,"grid_bins"),cv.size());auto nodes=vector(field(obj,"grid_nodes"),cv.size());
                grid_bins.resize(cv.size());grid_nodes.resize(cv.size());
                for(size_t i=0;i<cv.size();++i){
                    if(bins[i]<2.||std::floor(bins[i])!=bins[i]||nodes[i]<2.||std::floor(nodes[i])!=nodes[i])throw std::invalid_argument("invalid grid bins");
                    grid_bins[i]=static_cast<size_t>(bins[i]);grid_nodes[i]=static_cast<size_t>(nodes[i]);
                    const size_t expected=grid_bins[i]+(periods[i]>0.?0:1);if(grid_nodes[i]!=expected)throw std::invalid_argument("invalid grid node count");
                    if(periods[i]>0.&&std::abs((grid_ranges[2*i+1]-grid_ranges[2*i])-periods[i])>1e-10*std::max(1.,periods[i]))throw std::invalid_argument("periodic grid range mismatch");
                }
                size_t count=1u<<cv.size();for(size_t node:grid_nodes)count*=node;grid_values=vector(field(obj,"values"),static_cast<Py_ssize_t>(count));
                if(!finite(grid_values))throw std::invalid_argument("nonfinite grid coefficients");
            }
        }
        grad.resize(cv.size()*d);delta.resize(cv.size());row_scale.resize(cv.size());
        if(kind==1){hvp.resize(d);direction.resize(d);}
        if(kind==3){hill_factors.resize(cv.size());hill_derivatives.resize(cv.size());hill_gradient.resize(cv.size());}
        if(kind==4){grid_left.resize(cv.size());grid_fraction.resize(cv.size());grid_basis.resize(4*cv.size());grid_dbasis.resize(4*cv.size());grid_gradient.resize(cv.size());}
    }
    double apply(const double* q,const double* centroid,double* force,size_t P,const Vec& mass,double thermal_beta) const {
        if(kind==1){
            const double z=cv[0].metric(centroid,grad.data(),direction.data(),hvp.data(),mass);
            // The HVP has consumed direction; reuse it for a contiguous bead kick.
            for(size_t i=0;i<d;++i)direction[i]=hvp[i]/(thermal_beta*z);
            for(size_t b=0;b<P;++b)for(size_t i=0;i<d;++i)force[b*d+i]+=direction[i];
            return -static_cast<double>(P)*std::log(std::sqrt(z/(2.*3.14159265358979323846*thermal_beta)))/thermal_beta;
        }
        if constexpr(!Numeric)grad.resize(cv.size()*P*d);
        if constexpr(!Numeric){
            const size_t k=cv.size(),width=P*d;
            if(kind==2){
                if(k!=1)throw std::invalid_argument("wall bias needs one CV");
                const double value=cv[0].ring_into(q,centroid,P,grad.data());
                double excess=0.;
                if(has_lower&&value<lower)excess=value-lower;
                if(has_upper&&value>upper)excess+=value-upper;
                const double derivative=2.*kappa*excess;
                for(size_t j=0;j<width;++j)force[j]-=P*derivative*grad[j];
                return P*kappa*excess*excess;
            }
            if(kind==3){
                for(size_t i=0;i<k;++i)delta[i]=cv[i].ring_into(q,centroid,P,grad.data()+i*width);
                std::fill(hill_gradient.begin(),hill_gradient.end(),0.);
                double energy=0.;
                for(size_t h=0;h<hill_count;++h){
                    double term=hill_heights[h];
                    for(size_t i=0;i<k;++i){
                        gaussian(delta[i]-hill_centers[h*k+i],hill_sigma[i],periods[i],hill_factors[i],hill_derivatives[i]);
                        term*=hill_factors[i];
                    }
                    energy+=term;
                    for(size_t i=0;i<k;++i){
                        double derivative=hill_heights[h]*hill_derivatives[i];
                        for(size_t j=0;j<k;++j)if(j!=i)derivative*=hill_factors[j];
                        hill_gradient[i]+=derivative;
                    }
                }
                for(size_t i=0;i<k;++i)for(size_t j=0;j<width;++j)force[j]-=P*hill_gradient[i]*grad[i*width+j];
                return P*energy;
            }
            if(kind==4){
                for(size_t i=0;i<k;++i){
                    const double value=cv[i].ring_into(q,centroid,P,grad.data()+i*width);
                    if(!std::isfinite(value))throw std::invalid_argument("nonfinite grid CV value");
                    const double lo=grid_ranges[2*i],hi=grid_ranges[2*i+1],spacing=(hi-lo)/grid_bins[i];
                    double scaled=0.;
                    if(periods[i]>0.){
                        double wrapped=std::fmod(value-lo,periods[i]);if(wrapped<0.)wrapped+=periods[i];scaled=wrapped/spacing;
                    } else {
                        if(value<lo||value>hi)throw std::invalid_argument("grid CV value is outside its range");
                        scaled=(value-lo)/spacing;
                    }
                    const double left_value=std::floor(scaled);
                    grid_left[i]=std::min(grid_bins[i]-1,static_cast<size_t>(left_value));
                    grid_fraction[i]=scaled-static_cast<double>(grid_left[i]);
                    const double t=grid_fraction[i],t2=t*t,t3=t2*t;
                    grid_basis[4*i]=2.*t3-3.*t2+1.;grid_basis[4*i+1]=-2.*t3+3.*t2;
                    grid_basis[4*i+2]=(t3-2.*t2+t)*spacing;grid_basis[4*i+3]=(t3-t2)*spacing;
                    grid_dbasis[4*i]=(6.*t2-6.*t)/spacing;grid_dbasis[4*i+1]=(-6.*t2+6.*t)/spacing;
                    grid_dbasis[4*i+2]=3.*t2-4.*t+1.;grid_dbasis[4*i+3]=3.*t2-2.*t;
                }
                std::fill(grid_gradient.begin(),grid_gradient.end(),0.);double energy=0.;
                const size_t combinations=1u<< (2*k);
                for(size_t combo=0;combo<combinations;++combo){
                    size_t encoded=combo,mask=0,flat=0;std::array<size_t,2> choices{};
                    for(size_t i=0;i<k;++i){choices[i]=encoded%4;encoded/=4;if(choices[i]>=2)mask|=1u<<i;}
                    flat=mask;
                    for(size_t i=0;i<k;++i){
                        const size_t axis=grid_left[i]+choices[i]%2;
                        const size_t index=periods[i]>0.?axis%grid_nodes[i]:axis;
                        flat=flat*grid_nodes[i]+index;
                    }
                    const double coefficient=grid_values[flat];double term=coefficient;
                    for(size_t i=0;i<k;++i)term*=grid_basis[4*i+choices[i]];
                    energy+=term;
                    for(size_t axis=0;axis<k;++axis){
                        double derivative=coefficient;
                        for(size_t i=0;i<k;++i)derivative*=(i==axis?grid_dbasis[4*i+choices[i]]:grid_basis[4*i+choices[i]]);
                        grid_gradient[axis]+=derivative;
                    }
                }
                for(size_t i=0;i<k;++i)for(size_t j=0;j<width;++j)force[j]-=P*grid_gradient[i]*grad[i*width+j];
                return P*energy;
            }
        }
        const size_t k=cv.size(),width=Numeric?d:P*d;double e=0.;
        if constexpr(!Numeric)grad.resize(k*width);
        for(size_t i=0;i<k;++i){
            if constexpr(Numeric)delta[i]=cv[i].eval(centroid,grad.data()+i*width)-center[i];
            else {delta[i]=cv[i].ring_into(q,centroid,P,grad.data()+i*width)-center[i];
                if(periods[i]>0)delta[i]-=periods[i]*std::floor((delta[i]+.5*periods[i])/periods[i]);}
        }
        for(size_t i=0;i<k;++i){double kd=0.;for(size_t j=0;j<k;++j)kd+=K[i*k+j]*delta[j];
            // Keep each ABI's original bead-scaling order, including under FMA.
            if constexpr(Numeric){e+=.5*delta[i]*kd;
                for(size_t j=0;j<d;++j)for(size_t b=0;b<P;++b)force[b*d+j]-=kd*grad[i*d+j];}
            else {e+=P*.5*delta[i]*kd;for(size_t j=0;j<P*d;++j)force[j]-=P*kd*grad[i*width+j];}
        }
        return Numeric?static_cast<double>(P)*e:e;
    }
    double apply(const double* centroid,double* force,size_t P,const Vec& mass) const {
        return apply(nullptr,centroid,force,P,mass,beta);
    }
    template<class Integrator> double add(const Vec& q,const Vec& c,Vec& f,const Integrator& integrator,double thermal_beta) const {
        return apply(q.data(),c.data(),f.data(),integrator.beads,integrator.mass,thermal_beta);
    }
    // Tagged umbrella from centroid CV values/gradients evaluated once for the
    // whole bias stack. Returns apply()'s energy and leaves its force as row
    // terms: every bead row receives row[j]-=row_scale[i]*grad[i*d+j], in CV
    // order, exactly the per-element arithmetic of apply(). A centroid ring
    // Jacobian has identical rows gradient/P, so each is formed only once.
    double umbrella_terms(const double* values,const double* const* gradients,size_t P) const {
        const size_t k=cv.size();double e=0.;
        for(size_t i=0;i<k;++i){delta[i]=values[i]-center[i];
            if(periods[i]>0)delta[i]-=periods[i]*std::floor((delta[i]+.5*periods[i])/periods[i]);}
        for(size_t i=0;i<k;++i){double kd=0.;for(size_t j=0;j<k;++j)kd+=K[i*k+j]*delta[j];
            e+=P*.5*delta[i]*kd;row_scale[i]=P*kd;
            for(size_t j=0;j<d;++j)grad[i*d+j]=gradients[i][j]/P;
        }
        return e;
    }
    // Tagged flux metric from a shared metric z and Hessian-vector product;
    // every bead row receives row[j]+=direction[j].
    double flux_terms(double z,const double* hv,size_t P,double thermal_beta) const {
        for(size_t i=0;i<d;++i)direction[i]=hv[i]/(thermal_beta*z);
        return -static_cast<double>(P)*std::log(std::sqrt(z/(2.*3.14159265358979323846*thermal_beta)))/thermal_beta;
    }
};
} // namespace native_cv
#endif
