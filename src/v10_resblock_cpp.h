// v10 whole-ResBlock first-order autograd. One node owns all residual pairs.
// Pre-activation tensors already needed by dW carry sign information; no extra
// floating sign tensor is saved. Half gradients are widened per weight edge.
#pragma once
#include <ATen/ops/leaky_relu.h>
#include <ATen/ops/add.h>
#include <ATen/ops/bmm.h>
extern "C" {
int v10_coset_input_launch(const void*,void*,int,int,int,int,int,int,hipStream_t);
int v10_coset_output_launch(const void*,const void*,const void*,void*,int,int,int,int,int,hipStream_t);
int v10_implicit_launch(const void*,const void*,const void*,const void*,void*,void*,int,int,int,int,int,hipStream_t);
int v10_leaky_pair_launch(const void*,const void*,void*,void*,size_t,hipStream_t);
int v10_leaky_grad_launch(const void*,const void*,const void*,void*,size_t,hipStream_t);
}
namespace applio_v10 {
using Tensor=at::Tensor;
using Opt=std::optional<Tensor>;
using Grads=std::tuple<Tensor,Tensor,Tensor>;
static void checked(int rc,const char* msg){TORCH_CHECK(rc==0,msg," rc=",rc);}
static Tensor fused_conv(const Tensor& x,const Tensor& w,const Tensor& b,
                         int64_t D,int mode,const Tensor& residual,bool inference) {
    const int64_t B=x.size(0),C=x.size(1),T=x.size(2),K=w.size(2),P=D*(K-1)/2;
    const auto st=c10::hip::getCurrentHIPStream(x.device().index()).stream();
    if(mode!=3 && v9_use_coset(B,C,C,T,T,K,1,D,P,false)) {
        auto s=v9_coset_cpp::shape(x,w,b,D,false);
        auto& sc=get_scratch(x.device(),st);
        const int64_t reduction=int64_t(s.groups)*C;
        const int precision_mode=v10_coset_fp32_m_mode();
        const bool float_m=inference && C==128 &&
                           (precision_mode==2 || (precision_mode==1 && K==11));
        // U/V stay Half. Float M removes rounding before the inverse transform.
        // Count the actual active V+M footprint, separately from cached weights.
        const uint64_t vm_bytes=uint64_t(12)*(reduction+(float_m?2*C:C))*s.Nt;
        if(float_m && vm_bytes>v10_runtime::profile(x.device().index()).transform_budget) {
            ++sc.v10_fp32_m_budget_fallbacks;
            // Explicit native fallback cannot reselect Half-M Coset through c1d_fwd.
            auto a=at::leaky_relu(x,0.1);
            auto y=at::conv1d(a,w,b,{1},{P},{D},1);
            return residual.defined()?at::add(y,residual):y;
        }
        auto V=get_fp16_buf(sc.wino_v_buf,6*reduction*s.Nt,x.device(),1).view({6,reduction,s.Nt});
        static const bool shared_input=v9_policy::mask("APPLIO_HIP_V10_SHARED_INPUT",1)!=0;
        checked(v10_coset_input_launch(x.data_ptr(),V.data_ptr(),B,C,T,D,K,shared_input,st),"v10 coset input");
        auto U=v9_coset_cpp::transformed_weight(sc,w,s,false,st);
        auto M=(float_m ? get_fp32_buf(sc.v10_m_float_buf,6*C*s.Nt,x.device(),1)
                        : get_fp16_buf(sc.wino_m_buf,6*C*s.Nt,x.device(),1)).view({6,C,s.Nt});
        if(float_m) at::bmm_out(M,U,V,at::kFloat);
        else at::bmm_out(M,U,V);
        auto y=at::empty_like(x);
        checked(v10_coset_output_launch(M.data_ptr(),b.data_ptr(),residual.defined()?residual.data_ptr():nullptr,
            y.data_ptr(),B,C,T,D,float_m?1:0,st),"v10 coset output");
        if(float_m) ++sc.v10_fp32_m_calls;
        return y;
    }
    // Ragged C32 rows lose the vector load path; repeated scalar phi loads
    // outweighed removed launches in the measured one-pair stack. Keep the
    // whole C++ node while using its existing unfused Conv path for that case.
    if((C==64||(C==32 && (T%8)==0)) && T>=256 && mode!=3) {
        auto& sc=get_scratch(x.device(),st);
        auto packed=get_fp16_buf(sc.col_buf,C*C*K,x.device(),1);
        auto y=at::empty_like(x);
        const int rc=v10_implicit_launch(x.data_ptr(),w.data_ptr(),b.data_ptr(),
            residual.defined()?residual.data_ptr():nullptr,y.data_ptr(),packed.data_ptr(),B,C,T,K,D,st);
        if(!is_fallback_rc(rc)){checked(rc,"v10 implicit");return y;}
    }
    auto a=at::leaky_relu(x,0.1);
    auto y=mode==3 ? at::conv1d(a,w,b,{1},{P},{D},1) : c1d_fwd(a,w,b,1,D,P,mode);
    return residual.defined()?at::add(y,residual):y;
}
static Grads conv_backward(const Tensor& x,const Tensor& w,const Tensor& dy,
                          const std::vector<int64_t>& cfg,int j,
                          bool nx,bool nw,bool nb) {
    const int64_t D=cfg[j*5],P=D*(w.size(2)-1)/2;
    const int dx=cfg[j*5+2],dw=cfg[j*5+3],split=cfg[j*5+4];
    Tensor gx,gw,gb;
    const bool natx=nx&&dx==3,natw=nw&&dw==3;
    if(natx||natw){
        auto a=at::convolution_backward(dy,x,w,std::nullopt,{1},{P},{D},false,{0},1,{natx,natw,false});
        if(natx)gx=std::get<0>(a);
        if(natw)gw=std::get<1>(a);
    }
    if((nx&&!natx)||(nw&&!natw)||nb) {
        auto a=c1d_bwd(x,w,dy,1,D,P,nx&&!natx?dx:0,nw&&!natw?dw:0,nb,split);
        if(nx&&!natx)gx=std::get<0>(a);
        if(nw&&!natw)gw=std::get<1>(a);
        if(nb)gb=std::get<2>(a);
    }
    return {gx,gw,gb};
}
static Tensor forward_impl(const at::TensorList& inputs,
            const std::vector<Opt>& shadows,const std::vector<int64_t>& cfg,
            torch::autograd::AutogradContext* ctx,bool inference) {
    TORCH_CHECK(inputs.size()>=5 && (inputs.size()-1)%4==0,"v10 needs x + four tensors per residual pair");
    const int pairs=(inputs.size()-1)/4,convs=2*pairs;
    TORCH_CHECK(pairs<=3 && cfg.size()==size_t(convs*5) && shadows.size()==size_t(convs),"v10 config/shadow count");
    const auto& source=inputs[0];
    check_fp16_cuda(source,3,"v10 x",source.device());
    TORCH_CHECK(source.size(0)>=1&&source.size(0)<=16&&source.size(2)>0,"v10 batch/length");
    const int64_t C=source.size(1);
    TORCH_CHECK(C==32||C==64||C==128||C==256,"v10 channels");
    c10::DeviceGuard guard(source.device());
    std::vector<Tensor> halfw,halfb,saved;
    std::vector<int64_t> floats;
    for(int j=0;j<convs;++j) {
        const auto& w=inputs[1+2*j];const auto& b=inputs[2+2*j];
        TORCH_CHECK(w.is_cuda()&&w.device()==source.device()&&w.dim()==3&&w.size(0)==C&&w.size(1)==C&&
                    (w.size(2)==3||w.size(2)==7||w.size(2)==11)&&w.is_contiguous(),"v10 weight shape");
        TORCH_CHECK(b.is_cuda()&&b.device()==source.device()&&b.dim()==1&&b.numel()==C&&b.is_contiguous(),"v10 bias shape");
        TORCH_CHECK((w.scalar_type()==at::kHalf||w.scalar_type()==at::kFloat)&&
                    (b.scalar_type()==at::kHalf||b.scalar_type()==at::kFloat),"v10 weight/bias dtype");
        TORCH_CHECK(cfg[j*5]>0&&cfg[j*5]<=5&&cfg[j*5+4]>0,"v10 dilation/split");
        for(int k=1;k<=3;++k)TORCH_CHECK(cfg[j*5+k]>=1&&cfg[j*5+k]<=3,"v10 mode");
        const auto sh=shadows[j];
        if(sh.has_value())TORCH_CHECK(sh->defined()&&sh->is_contiguous()&&sh->device()==w.device()&&
            sh->scalar_type()==at::kHalf&&sh->sizes()==w.sizes()&&!sh->requires_grad(),"v10 detached shadow");
        Tensor wh,bh;
        if(w.scalar_type()==at::kHalf&&b.scalar_type()==at::kHalf){wh=w;bh=b;}
        else{
            auto cast=v7_cast3(std::nullopt,sh.has_value()?std::nullopt:Opt(w),Opt(b),true);
            wh=sh.has_value()?*sh:std::get<1>(cast);bh=std::get<2>(cast);
        }
        halfw.push_back(wh);halfb.push_back(bh);
        floats.push_back(w.scalar_type()==at::kFloat);floats.push_back(b.scalar_type()==at::kFloat);
    }
    // The Python module explicitly supplies eval && no-grad. Custom-autograd
    // forward always supplies false, including its internally disabled GradMode.
    const bool inference_precision=inference && ctx==nullptr;
    v10_policy::InferenceScope inference_scope(inference_precision);
    Tensor x=source;
    for(int i=0;i<pairs;++i){
        Tensor h=fused_conv(x,halfw[2*i],halfb[2*i],cfg[10*i],cfg[10*i+1],Tensor(),inference_precision);
        Tensor y=fused_conv(h,halfw[2*i+1],halfb[2*i+1],cfg[10*i+5],cfg[10*i+6],x,inference_precision);
        if(ctx){saved.push_back(x);saved.push_back(h);saved.push_back(halfw[2*i]);saved.push_back(halfw[2*i+1]);}
        x=y;
    }
    if(ctx){
        // TensorList inputs are expanded into individual gradient edges by C++.
        // Save originals too for version checks, including user mutation of a
        // source FP32 parameter after the detached half shadow was consumed.
        for(const auto& t:inputs)saved.push_back(t);
        ctx->save_for_backward(saved);ctx->saved_data["cfg"]=cfg;
        ctx->saved_data["floats"]=floats;ctx->saved_data["pairs"]=pairs;
        ctx->set_materialize_grads(false);
    }
    return x;
}
class ResBlockAutograd:public torch::autograd::Function<ResBlockAutograd>{
public:
    static Tensor forward(torch::autograd::AutogradContext* ctx,const at::TensorList& inputs,
                          const std::vector<Opt>& shadows,const std::vector<int64_t>& cfg){
        return forward_impl(inputs,shadows,cfg,ctx,false);
    }
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                  torch::autograd::variable_list grad_outputs){
        TORCH_CHECK(!at::GradMode::is_enabled(),"v10 ResBlock supports first-order gradients only");
        const int pairs=ctx->saved_data["pairs"].toInt();
        torch::autograd::variable_list grads(1+4*pairs+2);
        if(!grad_outputs[0].defined())return grads;
        auto saved=ctx->get_saved_variables();
        auto cfg=ctx->saved_data["cfg"].toIntVector();
        auto floats=ctx->saved_data["floats"].toIntVector();
        Tensor dy=grad_outputs[0].contiguous();
        c10::DeviceGuard guard(dy.device());
        const auto st=c10::hip::getCurrentHIPStream(dy.device().index()).stream();
        for(int i=pairs-1;i>=0;--i){
            const Tensor& x=saved[4*i];const Tensor& h=saved[4*i+1];
            const Tensor& w1=saved[4*i+2];const Tensor& w2=saved[4*i+3];
            auto ax=at::empty_like(x),ah=at::empty_like(h);
            checked(v10_leaky_pair_launch(x.data_ptr(),h.data_ptr(),ax.data_ptr(),ah.data_ptr(),x.numel(),st),"v10 reconstruct activations");
            const int edge=1+4*i;
            auto g2=conv_backward(ah,w2,dy,cfg,2*i+1,true,ctx->needs_input_grad(edge+2),ctx->needs_input_grad(edge+3));
            Tensor dh=std::get<0>(g2),dz=at::empty_like(dh);
            checked(v10_leaky_grad_launch(dh.data_ptr(),h.data_ptr(),nullptr,dz.data_ptr(),h.numel(),st),"v10 phi2 backward");
            const bool needx=i>0||ctx->needs_input_grad(0);
            auto g1=conv_backward(ax,w1,dz,cfg,2*i,needx,ctx->needs_input_grad(edge),ctx->needs_input_grad(edge+1));
            Tensor gw1=std::get<1>(g1),gb1=std::get<2>(g1),gw2=std::get<1>(g2),gb2=std::get<2>(g2);
            // Per-edge widening preserves weight norm FP32 accumulation.
            grads[edge]=gw1.defined()&&floats[4*i]?gw1.to(at::kFloat):gw1;
            grads[edge+1]=gb1.defined()&&floats[4*i+1]?gb1.to(at::kFloat):gb1;
            grads[edge+2]=gw2.defined()&&floats[4*i+2]?gw2.to(at::kFloat):gw2;
            grads[edge+3]=gb2.defined()&&floats[4*i+3]?gb2.to(at::kFloat):gb2;
            if(needx){
                Tensor dx=std::get<0>(g1),next=at::empty_like(dx);
                checked(v10_leaky_grad_launch(dx.data_ptr(),x.data_ptr(),dy.data_ptr(),next.data_ptr(),x.numel(),st),"v10 phi1 and skip backward");
                dy=next;
            }
        }
        if(ctx->needs_input_grad(0))grads[0]=dy;
        return grads;
    }
};
static Tensor resblock(const std::vector<Tensor>& inputs,const std::vector<Opt>& shadows,
                       const std::vector<int64_t>& cfg,bool inference){
    bool needs=false;for(const auto& t:inputs)needs|=t.requires_grad();
    if(!at::GradMode::is_enabled()||!needs)return forward_impl(at::TensorList(inputs),shadows,cfg,nullptr,inference);
    return ResBlockAutograd::apply(at::TensorList(inputs),shadows,cfg);
}
} // namespace applio_v10
void register_v10_resblock(pybind11::module_& m){
    m.def("v10_resblock",&applio_v10::resblock,pybind11::arg("tensors"),pybind11::arg("shadows"),
          pybind11::arg("config"),pybind11::arg("inference")=false);
}
