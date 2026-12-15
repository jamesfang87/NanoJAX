#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#if defined(NANOJAX_HAVE_CBLAS)
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

#include "grad/vjp.hpp"
#include "tensor/tensor.hpp"

namespace nanojax {

namespace detail {

/**
 * @brief Applies a binary element-wise operation with broadcasting.
 * Neither operand is copied and the result is dense.
 *
 * @tparam dtype Element type.
 * @tparam Op Callable mapping two @p dtype values to a @p dtype.
 * @param lhs Left-hand operand.
 * @param rhs Right-hand operand; must be broadcastable with @p lhs.
 * @param op Element-wise operation, applied as @c op(lhs, rhs).
 * @return A new contiguous tensor holding the result.
 * @throws std::logic_error If the shapes are not broadcastable.
 */
template <typename dtype, typename Op>
Tensor<dtype> binary_broadcast(const Tensor<dtype>& lhs, const Tensor<dtype>& rhs, Op op) {
    if (lhs.ndim() == rhs.ndim() &&
        std::equal(lhs.shape().begin(), lhs.shape().end(), rhs.shape().begin()) &&
        lhs.is_contiguous() && rhs.is_contiguous()) {
        auto result = Tensor<dtype>::uninitialized(lhs.shape());
        const dtype* lhs_data = lhs.data();
        const dtype* rhs_data = rhs.data();
        dtype* result_data = result.data();
        const size_t count = lhs.numel();
        for (size_t i = 0; i < count; ++i) {
            result_data[i] = op(lhs_data[i], rhs_data[i]);
        }
        return result;
    }

    const size_t ndim = std::max(lhs.ndim(), rhs.ndim());
    boost::container::small_vector<size_t, 4> shape(ndim, 1);

    for (size_t i = 0; i < rhs.ndim(); ++i) {
        shape[ndim - rhs.ndim() + i] = rhs.shape()[i];
    }
    for (size_t i = 0; i < lhs.ndim(); ++i) {
        size_t& dim = shape[ndim - lhs.ndim() + i];
        dim = std::max(dim, lhs.shape()[i]);
    }

    auto lhs_view = lhs.detach().broadcast(shape);
    auto rhs_view = rhs.detach().broadcast(shape);
    const auto lhs_stride = lhs_view.strides();
    const auto rhs_stride = rhs_view.strides();

    auto result = Tensor<dtype>::uninitialized(shape);
    const auto dst_stride = result.strides();

    const dtype* lhs_data = lhs_view.data();
    const dtype* rhs_data = rhs_view.data();

    size_t lhs_offset = 0;
    size_t rhs_offset = 0;
    size_t dst_offset = 0;

    boost::container::small_vector<size_t, 4> idx(ndim, 0);
    for (size_t count = result.numel(); count > 0; --count) {
        result.data()[dst_offset] = op(lhs_data[lhs_offset], rhs_data[rhs_offset]);

        // Advance to the next index in row-major order.
        for (size_t dim = ndim; dim-- > 0;) {
            ++idx[dim];
            lhs_offset += lhs_stride[dim];
            rhs_offset += rhs_stride[dim];
            dst_offset += dst_stride[dim];

            if (idx[dim] < shape[dim]) {
                break;
            }

            // Reset this index and carry into the next dimension.
            idx[dim] = 0;
            lhs_offset -= lhs_stride[dim] * shape[dim];
            rhs_offset -= rhs_stride[dim] * shape[dim];
            dst_offset -= dst_stride[dim] * shape[dim];
        }
    }

    return result;
}

/**
 * @brief Computes the broadcast shape of @p lhs and @p rhs.
 *
 * Align the two shapes from the right, treating missing leading dimensions as
 * one. For each aligned pair the result dimension is
 *
 *     S[i] = max(lhs[i], rhs[i])   when lhs[i] == 1 or rhs[i] == 1
 *
 * and lhs[i] == rhs[i] otherwise.
 *
 * @param lhs First shape.
 * @param rhs Second shape.
 * @return The broadcast shape.
 * @throws std::invalid_argument If a pair of aligned dimensions are neither
 *         equal nor one.
 */
inline boost::container::small_vector<size_t, 4> broadcast_shape(std::span<const size_t> lhs,
                                                                 std::span<const size_t> rhs) {
    const size_t ndim = std::max(lhs.size(), rhs.size());
    boost::container::small_vector<size_t, 4> shape(ndim, 1);

    for (size_t i = 0; i < rhs.size(); ++i) {
        shape[ndim - rhs.size() + i] = rhs[i];
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        const size_t dim = lhs[i];
        size_t& target = shape[ndim - lhs.size() + i];
        if (dim != 1 && target != 1 && dim != target) {
            throw std::invalid_argument{"shapes are not broadcastable"};
        }
        target = std::max(target, dim);
    }
    return shape;
}

/**
 * @brief Concatenates a batch shape with trailing dimensions.
 * @tparam Dims Dimension types, each convertible to @c size_t.
 * @param batch Leading dimensions.
 * @param dims Trailing dimensions.
 * @return A new shape holding @p batch followed by @p dims.
 */
template <typename... Dims>
boost::container::small_vector<size_t, 4> concat_shape(std::span<const size_t> batch,
                                                       Dims... dims) {
    boost::container::small_vector<size_t, 4> shape(batch.begin(), batch.end());
    shape.reserve(shape.size() + sizeof...(dims));
    (shape.push_back(static_cast<size_t>(dims)), ...);
    return shape;
}

#if defined(NANOJAX_HAVE_CBLAS)
template <typename dtype>
inline void unbatched_cblas_matmul(const dtype* pa, const dtype* pb, dtype* pc, size_t M, size_t K,
                                   size_t N) {
    if constexpr (std::is_same_v<dtype, float>) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(M),
                    static_cast<int>(N), static_cast<int>(K), 1.0f, pa, static_cast<int>(K), pb,
                    static_cast<int>(N), 0.0f, pc, static_cast<int>(N));
    } else if constexpr (std::is_same_v<dtype, double>) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(M),
                    static_cast<int>(N), static_cast<int>(K), 1.0, pa, static_cast<int>(K), pb,
                    static_cast<int>(N), 0.0, pc, static_cast<int>(N));
    }
}
#endif

template <typename dtype>
inline void unbatched_NO_cblas_matmul(const dtype* pa, const dtype* pb, dtype* pc, size_t M,
                                      size_t K, size_t N) {
    std::fill_n(pc, M * N, dtype{0});
    for (size_t i = 0; i < M; i++) {
        const dtype* a_row = pa + i * K;
        dtype* c_row = pc + i * N;
        for (size_t k = 0; k < K; ++k) {
            const dtype a_ik = a_row[k];
            const dtype* b_row = pb + k * N;
            for (size_t j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

template <typename dtype>
inline void unbatched_matmul(const dtype* pa, const dtype* pb, dtype* pc, size_t M, size_t K,
                             size_t N) {
#if defined(NANOJAX_HAVE_CBLAS)
    if constexpr (std::is_same_v<dtype, float> || std::is_same_v<dtype, double>)
        unbatched_cblas_matmul(pa, pb, pc, M, K, N);
    else
        unbatched_NO_cblas_matmul(pa, pb, pc, M, K, N);
#else
    unbatched_NO_cblas_matmul(pa, pb, pc, M, K, N);
#endif
}

template <typename dtype>
inline void unbatched_NO_cblas_matmul_transposed(const dtype* pa, const dtype* pb, dtype* pc,
                                                 size_t M, size_t K, size_t N, bool trans_a,
                                                 bool trans_b);

// C = op(A) @ op(B) where op(X) is X or X^T.  The stored matrices are
// row-major; for CBLAS this means lda = trans_a ? M : K and
// ldb = trans_b ? K : N.  Used by matmul backward to avoid materialising
// transposed operands with contiguous()/gather_to().
template <typename dtype>
inline void unbatched_matmul_transposed(const dtype* pa, const dtype* pb, dtype* pc, size_t M,
                                        size_t K, size_t N, bool trans_a, bool trans_b) {
#if defined(NANOJAX_HAVE_CBLAS)
    if constexpr (std::is_same_v<dtype, float>) {
        cblas_sgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                    trans_b ? CblasTrans : CblasNoTrans, static_cast<int>(M),
                    static_cast<int>(N), static_cast<int>(K), 1.0f, pa,
                    static_cast<int>(trans_a ? M : K), pb,
                    static_cast<int>(trans_b ? K : N), 0.0f, pc, static_cast<int>(N));
    } else if constexpr (std::is_same_v<dtype, double>) {
        cblas_dgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                    trans_b ? CblasTrans : CblasNoTrans, static_cast<int>(M),
                    static_cast<int>(N), static_cast<int>(K), 1.0, pa,
                    static_cast<int>(trans_a ? M : K), pb,
                    static_cast<int>(trans_b ? K : N), 0.0, pc, static_cast<int>(N));
    } else {
        unbatched_NO_cblas_matmul_transposed(pa, pb, pc, M, K, N, trans_a, trans_b);
    }
#else
    unbatched_NO_cblas_matmul_transposed(pa, pb, pc, M, K, N, trans_a, trans_b);
#endif
}

template <typename dtype>
inline void unbatched_NO_cblas_matmul_transposed(const dtype* pa, const dtype* pb, dtype* pc,
                                                 size_t M, size_t K, size_t N, bool trans_a,
                                                 bool trans_b) {
    const size_t lda = trans_a ? M : K;
    const size_t ldb = trans_b ? K : N;
    std::fill_n(pc, M * N, dtype{0});
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            dtype acc = dtype{0};
            for (size_t k = 0; k < K; ++k) {
                const dtype av = trans_a ? pa[k * lda + i] : pa[i * lda + k];
                const dtype bv = trans_b ? pb[j * ldb + k] : pb[k * ldb + j];
                acc += av * bv;
            }
            pc[i * N + j] = acc;
        }
    }
}

// A batched, broadcast-aware matmul for transposed operands, used only in the
// first-order matmul VJP.  Falls back to a contiguous copy for rank-1 or
// non-contiguous inputs.
template <typename dtype>
Tensor<dtype> matmul_transposed(const Tensor<dtype>& lhs, const Tensor<dtype>& rhs,
                                bool trans_lhs, bool trans_rhs) {
    if (lhs.ndim() == 0 || rhs.ndim() == 0) {
        throw std::invalid_argument{"matmul requires operands of rank at least one"};
    }

    const bool promoted_lhs = lhs.ndim() == 1;
    const bool promoted_rhs = rhs.ndim() == 1;
    Tensor<dtype> lhs_p = (promoted_lhs ? lhs.unsqueeze(0) : lhs).contiguous();
    Tensor<dtype> rhs_p = (promoted_rhs ? rhs.unsqueeze(rhs.ndim()) : rhs).contiguous();

    // Transposing a promoted rank-1 operand is the identity.
    const bool use_trans_lhs = trans_lhs && !promoted_lhs;
    const bool use_trans_rhs = trans_rhs && !promoted_rhs;

    const size_t lrank = lhs_p.ndim();
    const size_t rrank = rhs_p.ndim();
    const size_t M = use_trans_lhs ? lhs_p.shape()[lrank - 1] : lhs_p.shape()[lrank - 2];
    const size_t K_lhs =
        use_trans_lhs ? lhs_p.shape()[lrank - 2] : lhs_p.shape()[lrank - 1];
    const size_t K_rhs =
        use_trans_rhs ? rhs_p.shape()[rrank - 1] : rhs_p.shape()[rrank - 2];
    const size_t N = use_trans_rhs ? rhs_p.shape()[rrank - 2] : rhs_p.shape()[rrank - 1];
    if (K_lhs != K_rhs) {
        throw std::invalid_argument{"Invalid dimensions of lhs and rhs for matmul"};
    }

    auto batch = broadcast_shape(lhs_p.shape().first(lrank - 2), rhs_p.shape().first(rrank - 2));
    const size_t batch_extent =
        std::accumulate(batch.begin(), batch.end(), size_t{1}, std::multiplies{});

    auto lhs_shape = concat_shape(batch, lhs_p.shape()[lrank - 2], lhs_p.shape()[lrank - 1]);
    auto rhs_shape = concat_shape(batch, rhs_p.shape()[rrank - 2], rhs_p.shape()[rrank - 1]);
    auto out_shape = concat_shape(batch, M, N);

    auto a = lhs_p.detach().broadcast(lhs_shape);
    auto b = rhs_p.detach().broadcast(rhs_shape);
    auto c = Tensor<dtype>::uninitialized(out_shape);

    const size_t bndim = batch.size();
    const auto shape = a.shape();
    const auto a_stride = a.strides();
    const auto b_stride = b.strides();
    const auto c_stride = c.strides();
    const dtype* a_data = a.data();
    const dtype* b_data = b.data();
    dtype* c_data = c.data();

    size_t a_offset = 0;
    size_t b_offset = 0;
    size_t c_offset = 0;
    boost::container::small_vector<size_t, 4> idx(bndim, 0);
    for (size_t count = batch_extent; count > 0; --count) {
        unbatched_matmul_transposed(a_data + a_offset, b_data + b_offset, c_data + c_offset, M,
                                    K_lhs, N, use_trans_lhs, use_trans_rhs);

        for (size_t dim = bndim; dim-- > 0;) {
            ++idx[dim];
            a_offset += a_stride[dim];
            b_offset += b_stride[dim];
            c_offset += c_stride[dim];

            const size_t extent = shape[dim];
            if (idx[dim] < extent) {
                break;
            }

            idx[dim] = 0;
            a_offset -= a_stride[dim] * extent;
            b_offset -= b_stride[dim] * extent;
            c_offset -= c_stride[dim] * extent;
        }
    }

    if (!promoted_lhs && !promoted_rhs) {
        return c;
    }

    boost::container::small_vector<size_t, 4> final_shape(out_shape.begin(), out_shape.end());
    if (promoted_lhs) {
        final_shape.erase(final_shape.end() - 2);
    }
    if (promoted_rhs) {
        final_shape.pop_back();
    }
    return c.reshape(final_shape);
}

} // namespace detail

/**
 * @brief Adds two tensors element-wise with broadcasting.
 * @param lhs Left-hand operand.
 * @param rhs Right-hand operand; must be broadcastable with @p lhs.
 * @return A new contiguous tensor holding the element-wise sum.
 * @throws std::logic_error If the shapes are not broadcastable.
 */
template <typename dtype>
Tensor<dtype> operator+(const Tensor<dtype>& lhs, const Tensor<dtype>& rhs) {
    auto result = detail::binary_broadcast(lhs, rhs, [](dtype a, dtype b) { return a + b; });
    vjp::add(lhs, rhs, result);
    return result;
}

/**
 * @brief Subtracts two tensors element-wise with broadcasting.
 * @param lhs Left-hand operand.
 * @param rhs Right-hand operand; must be broadcastable with @p lhs.
 * @return A new contiguous tensor holding the element-wise difference.
 * @throws std::logic_error If the shapes are not broadcastable.
 */
template <typename dtype>
Tensor<dtype> operator-(const Tensor<dtype>& lhs, const Tensor<dtype>& rhs) {
    auto result = detail::binary_broadcast(lhs, rhs, [](dtype a, dtype b) { return a - b; });
    vjp::sub(lhs, rhs, result);
    return result;
}

/**
 * @brief Multiplies two tensors element-wise with broadcasting.
 * @param lhs Left-hand operand.
 * @param rhs Right-hand operand; must be broadcastable with @p lhs.
 * @return A new contiguous tensor holding the element-wise product.
 * @throws std::logic_error If the shapes are not broadcastable.
 */
template <typename dtype>
Tensor<dtype> operator*(const Tensor<dtype>& lhs, const Tensor<dtype>& rhs) {
    auto result = detail::binary_broadcast(lhs, rhs, [](dtype a, dtype b) { return a * b; });
    vjp::mul(lhs, rhs, result);
    return result;
}

/**
 * @brief Divides two tensors element-wise with broadcasting.
 * @param lhs Left-hand operand.
 * @param rhs Right-hand operand; must be broadcastable with @p lhs.
 * @return A new contiguous tensor holding the element-wise quotient.
 * @throws std::logic_error If the shapes are not broadcastable.
 */
template <typename dtype>
Tensor<dtype> operator/(const Tensor<dtype>& lhs, const Tensor<dtype>& rhs) {
    auto result = detail::binary_broadcast(lhs, rhs, [](dtype a, dtype b) { return a / b; });
    vjp::div(lhs, rhs, result);
    return result;
}

/**
 * @brief Negates every element of a tensor.
 * @param tensor The tensor to negate.
 * @return A new contiguous tensor with each element negated.
 */
template <typename dtype> Tensor<dtype> operator-(const Tensor<dtype>& tensor) {
    auto result = tensor.map([](dtype element) { return -element; });
    vjp::neg(tensor, result);
    return result;
}

/**
 * @brief Adds a scalar to every element of a tensor.
 * @param tensor The tensor.
 * @param scalar Value added to each element.
 * @return A new contiguous tensor with @p scalar added element-wise.
 */
template <typename dtype> Tensor<dtype> operator+(const Tensor<dtype>& tensor, dtype scalar) {
    auto result = tensor.map([scalar](dtype element) { return element + scalar; });
    vjp::scalar_add(tensor, result);
    return result;
}

/**
 * @brief Adds a scalar to every element of a tensor.
 * @param scalar Value added to each element.
 * @param tensor The tensor.
 * @return A new contiguous tensor with @p scalar added element-wise.
 */
template <typename dtype> Tensor<dtype> operator+(dtype scalar, const Tensor<dtype>& tensor) {
    return tensor + scalar;
}

/**
 * @brief Subtracts a scalar from every element of a tensor.
 * @param tensor The tensor.
 * @param scalar Value subtracted from each element.
 * @return A new contiguous tensor with @p scalar subtracted element-wise.
 */
template <typename dtype> Tensor<dtype> operator-(const Tensor<dtype>& tensor, dtype scalar) {
    auto result = tensor.map([scalar](dtype element) { return element - scalar; });
    vjp::lhs_scalar_sub(tensor, result);
    return result;
}

/**
 * @brief Subtracts every element of a tensor from a scalar.
 * @param scalar Value each element is subtracted from.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding @p scalar minus each element.
 */
template <typename dtype> Tensor<dtype> operator-(dtype scalar, const Tensor<dtype>& tensor) {
    auto result = tensor.map([scalar](dtype element) { return scalar - element; });
    vjp::rhs_scalar_sub(tensor, result);
    return result;
}

/**
 * @brief Multiplies every element of a tensor by a scalar.
 * @param tensor The tensor.
 * @param scalar Value multiplied into each element.
 * @return A new contiguous tensor with each element scaled by @p scalar.
 */
template <typename dtype> Tensor<dtype> operator*(const Tensor<dtype>& tensor, dtype scalar) {
    auto result = tensor.map([scalar](dtype element) { return element * scalar; });
    vjp::scalar_mul(tensor, scalar, result);
    return result;
}

/**
 * @brief Multiplies every element of a tensor by a scalar.
 * @param scalar Value multiplied into each element.
 * @param tensor The tensor.
 * @return A new contiguous tensor with each element scaled by @p scalar.
 */
template <typename dtype> Tensor<dtype> operator*(dtype scalar, const Tensor<dtype>& tensor) {
    return tensor * scalar;
}

/**
 * @brief Divides every element of a tensor by a scalar.
 * @param tensor The tensor.
 * @param scalar Value each element is divided by.
 * @return A new contiguous tensor with each element divided by @p scalar.
 */
template <typename dtype> Tensor<dtype> operator/(const Tensor<dtype>& tensor, dtype scalar) {
    auto result = tensor.map([scalar](dtype element) { return element / scalar; });
    vjp::lhs_scalar_div(tensor, scalar, result);
    return result;
}

/**
 * @brief Divides a scalar by every element of a tensor.
 * @param scalar The numerator.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding @p scalar divided by each element.
 */
template <typename dtype> Tensor<dtype> operator/(dtype scalar, const Tensor<dtype>& tensor) {
    auto result = tensor.map([scalar](dtype element) { return scalar / element; });
    vjp::rhs_scalar_div(scalar, tensor, result);
    return result;
}

/**
 * @brief Computes the matrix product of two tensors.
 *
 * Rank-0 operands are rejected.
 * A rank-1 @p lhs is treated as a @c (1,K) matrix and a rank-1 @p rhs as a
 * @c (K,1) matrix. If such promotions occur, any dimension added is removed from the
 * product.
 *
 * @param lhs Left-hand operand, shaped @c (M,K) or @c (K,).
 * @param rhs Right-hand operand, shaped @c (K,N) or @c (K,).
 * @return The product.
 * @throws std::invalid_argument If an operand is rank-0 or the inner dimensions
 *         do not agree.
 */
template <typename dtype> Tensor<dtype> matmul(const Tensor<dtype>& lhs, const Tensor<dtype>& rhs) {
    if (lhs.ndim() == 0 || rhs.ndim() == 0) {
        throw std::invalid_argument{"matmul requires operands of rank at least one"};
    }

    const bool promoted_lhs = lhs.ndim() == 1;
    const bool promoted_rhs = rhs.ndim() == 1;
    const Tensor<dtype> lhs_p = promoted_lhs ? lhs.unsqueeze(0) : lhs;
    const Tensor<dtype> rhs_p = promoted_rhs ? rhs.unsqueeze(rhs.ndim()) : rhs;

    const size_t M = lhs_p.shape()[lhs_p.ndim() - 2];
    const size_t K = lhs_p.shape()[lhs_p.ndim() - 1];
    const size_t N = rhs_p.shape()[rhs_p.ndim() - 1];
    if (rhs_p.shape()[rhs_p.ndim() - 2] != K) {
        throw std::invalid_argument{"Invalid dimensions of lhs and rhs for matmul"};
    }

    auto batch = detail::broadcast_shape(lhs_p.shape().first(lhs_p.ndim() - 2),
                                         rhs_p.shape().first(rhs_p.ndim() - 2));
    const size_t batch_extent =
        std::accumulate(batch.begin(), batch.end(), size_t{1}, std::multiplies{});

    auto lhs_shape = detail::concat_shape(batch, M, K);
    auto rhs_shape = detail::concat_shape(batch, K, N);
    auto out_shape = detail::concat_shape(batch, M, N);

    auto a = lhs_p.contiguous().detach().broadcast(lhs_shape);
    auto b = rhs_p.contiguous().detach().broadcast(rhs_shape);
    auto c = Tensor<dtype>::uninitialized(out_shape);

    const size_t bndim = batch.size();
    const auto shape = a.shape();
    const auto a_stride = a.strides();
    const auto b_stride = b.strides();
    const auto c_stride = c.strides();
    const dtype* a_data = a.data();
    const dtype* b_data = b.data();
    dtype* c_data = c.data();

    size_t a_offset = 0;
    size_t b_offset = 0;
    size_t c_offset = 0;
    boost::container::small_vector<size_t, 4> idx(bndim, 0);
    for (size_t count = batch_extent; count > 0; --count) {
        detail::unbatched_matmul(a_data + a_offset, b_data + b_offset, c_data + c_offset, M, K, N);

        for (size_t dim = bndim; dim-- > 0;) {
            ++idx[dim];
            a_offset += a_stride[dim];
            b_offset += b_stride[dim];
            c_offset += c_stride[dim];

            const size_t extent = shape[dim];
            if (idx[dim] < extent) {
                break;
            }

            // Reset this index and carry into the next dimension.
            idx[dim] = 0;
            a_offset -= a_stride[dim] * extent;
            b_offset -= b_stride[dim] * extent;
            c_offset -= c_stride[dim] * extent;
        }
    }

    vjp::matmul(lhs_p, rhs_p, c);

    if (!promoted_lhs && !promoted_rhs) {
        return c;
    }

    boost::container::small_vector<size_t, 4> final_shape(out_shape.begin(), out_shape.end());
    if (promoted_lhs) {
        final_shape.erase(final_shape.end() - 2);
    }
    if (promoted_rhs) {
        final_shape.pop_back();
    }
    return c.reshape(final_shape);
}

/**
 * @brief Places @p g into a zero tensor of @p full_shape along @p dim.
 *
 * This is the adjoint (transpose) of Tensor::slice: it writes @p g's elements at
 * positions start, start+step, start+2*step, ... along @p dim and leaves every
 * other element zero. @p g must have the same rank as @p full_shape and match it
 * on every dimension other than @p dim.
 *
 * @param g Values to place.
 * @param full_shape Shape of the result.
 * @param dim Dimension along which to place.
 * @param start First placement position along @p dim.
 * @param step Distance between successive placements along @p dim.
 * @return A new dense tensor of shape @p full_shape.
 */
template <typename dtype>
Tensor<dtype> scatter(const Tensor<dtype>& g, std::span<const size_t> full_shape, size_t dim,
                      size_t start, size_t step) {
    const size_t rank = full_shape.size();
    if (dim >= rank) {
        throw std::out_of_range{"scatter dim is out of range"};
    }
    if (step == 0) {
        throw std::invalid_argument{"scatter step cannot be zero"};
    }
    if (g.ndim() != rank) {
        throw std::invalid_argument{"scatter requires g to have the result's rank"};
    }

    const size_t count = g.shape()[dim];
    for (size_t d = 0; d < rank; ++d) {
        if (d != dim && g.shape()[d] != full_shape[d]) {
            throw std::invalid_argument{"scatter shape mismatch"};
        }
    }
    if (count > 0 && start + (count - 1) * step >= full_shape[dim]) {
        throw std::out_of_range{"scatter position is out of range"};
    }

    auto out = Tensor<dtype>::zeros(full_shape);
    if (count > 0) {
        const auto g_cont = g.contiguous();

        const auto* src = g_cont.data();
        auto* dst = out.data();

        boost::container::small_vector<size_t, 4> src_stride(rank);
        boost::container::small_vector<size_t, 4> dst_stride(rank);
        size_t src_extent = 1;
        size_t dst_extent = 1;
        for (size_t d = rank; d-- > 0;) {
            src_stride[d] = src_extent;
            src_extent *= g_cont.shape()[d];
            dst_stride[d] = dst_extent;
            dst_extent *= full_shape[d];
        }

        const size_t g_count = g_cont.numel();
        for (size_t i = 0; i < g_count; ++i) {
            size_t rem = i, offset = 0;
            for (size_t d = 0; d < rank; ++d) {
                const size_t coord = rem / src_stride[d];
                rem %= src_stride[d];
                const size_t fcoord = (d == dim) ? start + coord * step : coord;
                offset += fcoord * dst_stride[d];
            }
            dst[offset] = src[i];
        }
    }

    vjp::scatter(g, out, dim, start, step);
    return out;
}

inline std::array<size_t, 2> out_shape(size_t H, size_t W, size_t KH, size_t KW, size_t dh,
                                       size_t dw, size_t ph, size_t pw, size_t sh, size_t sw) {
    const size_t eff_h = dh * (KH - 1) + 1;
    const size_t eff_w = dw * (KW - 1) + 1;

    if (H + 2 * ph < eff_h || W + 2 * pw < eff_w) {
        throw std::invalid_argument{"kernel is larger than the padded input"};
    }

    const size_t OH = (H + 2 * ph - eff_h) / sh + 1;
    const size_t OW = (W + 2 * pw - eff_w) / sw + 1;
    return {OH, OW};
}

template <typename dtype>
Tensor<dtype> im2col(const Tensor<dtype>& im, size_t KH, size_t KW, size_t dh, size_t dw, size_t ph,
                     size_t pw, size_t sh, size_t sw) {

    if (im.ndim() != 4) {
        throw std::invalid_argument{"im2col expects a rank-4 (N, C, H, W) input"};
    }

    const size_t B = im.shape()[0], C_in = im.shape()[1];
    const size_t H = im.shape()[2], W = im.shape()[3];
    const auto [OH, OW] = out_shape(H, W, KH, KW, dh, dw, ph, pw, sh, sw);

    auto cols = Tensor<dtype>::uninitialized({B, C_in * KH * KW, OH * OW});

    const auto src = im.contiguous();
    const dtype* in = src.data();
    dtype* out = cols.data();

    for (size_t b = 0; b < B; ++b) {
        for (size_t c = 0; c < C_in; ++c) {
            for (size_t kh = 0; kh < KH; ++kh) {
                for (size_t kw = 0; kw < KW; ++kw) {
                    size_t row = (c * KH + kh) * KW + kw;
                    for (size_t oh = 0; oh < OH; ++oh) {
                        for (size_t ow = 0; ow < OW; ++ow) {
                            long ih = (long)oh * sh + (long)kh * dh - (long)ph;
                            long iw = (long)ow * sw + (long)kw * dw - (long)pw;

                            dtype v = dtype{0};
                            if (ih >= 0 && ih < (long)H && iw >= 0 && iw < (long)W) {
                                v = in[((b * C_in + c) * H + (size_t)ih) * W + (size_t)iw];
                            }

                            out[((b * C_in * KH * KW) + row) * (OH * OW) + (oh * OW + ow)] = v;
                        }
                    }
                }
            }
        }
    }
    vjp::im2col(im, cols, KH, KW, dh, dw, ph, pw, sh, sw);
    return cols;
}

template <typename dtype>
Tensor<dtype> col2im(const Tensor<dtype>& cols, size_t C_in, size_t H, size_t W, size_t KH,
                     size_t KW, size_t dh, size_t dw, size_t ph, size_t pw, size_t sh, size_t sw) {

    if (cols.ndim() != 3) {
        throw std::invalid_argument{"im2col expects a rank-4 (B, K, L) input"};
    }

    const size_t B = cols.shape()[0];
    const auto [OH, OW] = out_shape(H, W, KH, KW, dh, dw, ph, pw, sh, sw);
    auto im = Tensor<dtype>::zeros({B, C_in, H, W});

    const auto src = cols.contiguous();
    const dtype* in = src.data();
    dtype* out = im.data();

    for (size_t b = 0; b < B; ++b) {
        for (size_t c = 0; c < C_in; ++c) {
            for (size_t kh = 0; kh < KH; ++kh) {
                for (size_t kw = 0; kw < KW; ++kw) {
                    size_t row = (c * KH + kh) * KW + kw;
                    for (size_t oh = 0; oh < OH; ++oh) {
                        for (size_t ow = 0; ow < OW; ++ow) {
                            long ih = (long)oh * sh + (long)kh * dh - (long)ph;
                            long iw = (long)ow * sw + (long)kw * dw - (long)pw;

                            if (ih >= 0 && ih < (long)H && iw >= 0 && iw < (long)W) {
                                dtype v =
                                    in[((b * C_in * KH * KW) + row) * (OH * OW) + (oh * OW + ow)];
                                out[((b * C_in + c) * H + (size_t)ih) * W + (size_t)iw] += v;
                            }
                        }
                    }
                }
            }
        }
    }
    vjp::col2im(cols, im, KH, KW, dh, dw, ph, pw, sh, sw);
    return im;
}

template <typename dtype>
Tensor<dtype> conv2D(const Tensor<dtype>& im, const Tensor<dtype>& ker_flat, size_t C_out,
                     size_t KH, size_t KW, size_t dh, size_t dw, size_t ph, size_t pw, size_t sh,
                     size_t sw) {
    if (im.ndim() != 4) {
        throw std::invalid_argument{"conv2D expects a rank-4 (N, C, H, W) input"};
    }

    const size_t B = im.shape()[0];
    const size_t C_in = im.shape()[1];
    const size_t H = im.shape()[2];
    const size_t W = im.shape()[3];
    const auto [OH, OW] = out_shape(H, W, KH, KW, dh, dw, ph, pw, sh, sw);

    auto ker = ker_flat.reshape({C_out, C_in * KH * KW});
    auto col = im2col(im, KH, KW, dh, dw, ph, pw, sh, sw);
    return matmul(ker, col).reshape({B, C_out, OH, OW});
}

// TODO: Speed these ops up

/**
 * @brief Applies the exponential function to every element.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding element-wise @c exp.
 */
template <typename dtype> Tensor<dtype> exp(const Tensor<dtype>& tensor) {
    auto result = tensor.map([](dtype element) { return std::exp(element); });
    vjp::exp(tensor, result);
    return result;
}

/**
 * @brief Applies the natural logarithm to every element.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding element-wise @c log.
 */
template <typename dtype> Tensor<dtype> log(const Tensor<dtype>& tensor) {
    auto result = tensor.map([](dtype element) { return std::log(element); });
    vjp::log(tensor, result);
    return result;
}

/**
 * @brief Applies the square root to every element.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding element-wise @c sqrt.
 */
template <typename dtype> Tensor<dtype> sqrt(const Tensor<dtype>& tensor) {
    auto result = tensor.map([](dtype element) { return std::sqrt(element); });
    vjp::sqrt(tensor, result);
    return result;
}

/**
 * @brief Raises every element to a power.
 * @param tensor The tensor.
 * @param exponent Exponent each element is raised to.
 * @return A new contiguous tensor holding element-wise powers.
 */
template <typename dtype> Tensor<dtype> pow(const Tensor<dtype>& tensor, dtype exponent) {
    // TODO: special case integer exponents
    auto result = tensor.map([exponent](dtype element) { return std::pow(element, exponent); });
    vjp::pow(tensor, exponent, result);
    return result;
}

/**
 * @brief Takes the absolute value of every element.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding element-wise absolute values.
 */
template <typename dtype> Tensor<dtype> abs(const Tensor<dtype>& tensor) {
    auto result = tensor.map([](dtype element) { return std::abs(element); });
    vjp::abs(tensor, result);
    return result;
}

/**
 * @brief Applies the rectified linear unit element-wise.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding @c max(0, x) per element.
 */
template <typename dtype> Tensor<dtype> relu(const Tensor<dtype>& tensor) {
    auto result = tensor.map([](dtype element) { return element > dtype{0} ? element : dtype{0}; });
    vjp::relu(tensor, result);
    return result;
}

/**
 * @brief Applies the logistic sigmoid element-wise.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding @c 1/(1+exp(-x)) per element.
 */
template <typename dtype> Tensor<dtype> sigmoid(const Tensor<dtype>& tensor) {
    auto result =
        tensor.map([](dtype element) { return dtype{1} / (dtype{1} + std::exp(-element)); });
    vjp::sigmoid(tensor, result);
    return result;
}

/**
 * @brief Applies the hyperbolic tangent element-wise.
 * @param tensor The tensor.
 * @return A new contiguous tensor holding element-wise @c tanh.
 */
template <typename dtype> Tensor<dtype> tanh(const Tensor<dtype>& tensor) {
    auto result = tensor.map([](dtype element) { return std::tanh(element); });
    vjp::tanh(tensor, result);
    return result;
}

/**
 * @brief Sums every element.
 * @param tensor The tensor.
 * @return A rank-0 tensor holding the total.
 */
template <typename dtype> Tensor<dtype> sum(const Tensor<dtype>& tensor) {
    Tensor<dtype> result = Tensor<dtype>::zeros({});
    const auto ndim = tensor.ndim();
    const auto shape = tensor.shape();
    const auto stride = tensor.strides();

    size_t src_offset = 0;
    boost::container::small_vector<size_t, 4> idx(ndim, 0);
    for (size_t count = tensor.numel(); count > 0; --count) {
        result.data()[0] += tensor.data()[src_offset];

        for (size_t dim = ndim; dim-- > 0;) {
            ++idx[dim];
            src_offset += stride[dim];
            if (idx[dim] < shape[dim]) {
                break;
            }
            idx[dim] = 0;
            src_offset -= stride[dim] * shape[dim];
        }
    }

    vjp::sum(tensor, result);
    return result;
}

/**
 * @brief Sums along one dimension.
 * @param tensor The tensor.
 * @param axis Dimension to reduce; must be less than the tensor's rank.
 * @return A tensor with @p axis removed.
 * @throws std::out_of_range If @p axis is not less than the tensor's rank.
 */
template <typename dtype> Tensor<dtype> sum(const Tensor<dtype>& tensor, size_t axis) {
    if (axis >= tensor.ndim()) {
        throw std::out_of_range{"Tensor::sum: axis is out of range"};
    }

    boost::container::small_vector<size_t, 4> out_shape;
    out_shape.reserve(tensor.ndim() - 1);
    for (size_t d = 0; d < tensor.ndim(); ++d) {
        if (d != axis) {
            out_shape.push_back(tensor.shape()[d]);
        }
    }

    auto result = Tensor<dtype>::zeros(out_shape);

    const auto out_stride = result.strides();
    boost::container::small_vector<size_t, 4> dst_stride(tensor.ndim(), 0);
    for (size_t d = 0; d < tensor.ndim(); ++d) {
        if (d < axis) {
            dst_stride[d] = out_stride[d];
        } else if (d > axis) {
            dst_stride[d] = out_stride[d - 1];
        }
    }

    const auto ndim = tensor.ndim();
    const auto shape = tensor.shape();
    const auto stride = tensor.strides();
    const dtype* src = tensor.data();
    dtype* dst = result.data();

    size_t src_offset = 0;
    size_t dst_offset = 0;
    boost::container::small_vector<size_t, 4> idx(ndim, 0);
    for (size_t count = tensor.numel(); count > 0; --count) {
        dst[dst_offset] += src[src_offset];

        for (size_t dim = ndim; dim-- > 0;) {
            ++idx[dim];
            src_offset += stride[dim];
            dst_offset += dst_stride[dim];
            if (idx[dim] < shape[dim]) {
                break;
            }
            idx[dim] = 0;
            src_offset -= stride[dim] * shape[dim];
            dst_offset -= dst_stride[dim] * shape[dim];
        }
    }

    vjp::sum(tensor, axis, result);
    return result;
}

/**
 * @brief Averages every element.
 * @param tensor The tensor.
 * @return A rank-0 tensor holding the mean.
 * @throws std::invalid_argument If @p tensor has no elements.
 */
template <typename dtype> Tensor<dtype> mean(const Tensor<dtype>& tensor) {
    if (tensor.numel() == 0) {
        throw std::invalid_argument{"mean requires a non-empty tensor"};
    }

    return sum(tensor) / static_cast<dtype>(tensor.numel());
}

/**
 * @brief Averages along one dimension.
 * @param tensor The tensor.
 * @param axis Dimension to reduce; must be less than the tensor's rank.
 * @return A tensor with @p axis removed.
 * @throws std::out_of_range If @p axis is not less than the tensor's rank.
 * @throws std::invalid_argument If the reduced dimension has no elements.
 */
template <typename dtype> Tensor<dtype> mean(const Tensor<dtype>& tensor, size_t axis) {
    if (axis >= tensor.ndim()) {
        throw std::out_of_range{"mean axis is out of range"};
    }
    const size_t extent = tensor.shape()[axis];
    if (extent == 0) {
        throw std::invalid_argument{"mean requires a non-empty reduction axis"};
    }

    return sum(tensor, axis) / static_cast<dtype>(extent);
}

/**
 * @brief Finds the largest element.
 * @param tensor The tensor.
 * @return A rank-0 tensor holding the maximum.
 * @throws std::invalid_argument If @p tensor has no elements.
 */
template <typename dtype> Tensor<dtype> max(const Tensor<dtype>& tensor) {
    if (tensor.numel() == 0) {
        throw std::invalid_argument{"max requires a non-empty tensor"};
    }

    Tensor<dtype> result = Tensor<dtype>::value({}, tensor.data()[0]);
    size_t flat_idx = 0;
    const auto ndim = tensor.ndim();
    const auto shape = tensor.shape();
    const auto stride = tensor.strides();

    size_t src_offset = 0;
    boost::container::small_vector<size_t, 4> idx(ndim, 0);
    for (size_t count = tensor.numel(); count > 0; --count) {
        if (tensor.data()[src_offset] > result.data()[0]) {
            result.data()[0] = tensor.data()[src_offset];
            flat_idx = tensor.numel() - count;
        }

        for (size_t dim = ndim; dim-- > 0;) {
            ++idx[dim];
            src_offset += stride[dim];
            if (idx[dim] < shape[dim]) {
                break;
            }
            idx[dim] = 0;
            src_offset -= stride[dim] * shape[dim];
        }
    }

    vjp::max(tensor, flat_idx, result);
    return result;
}

/**
 * @brief Finds the smallest element.
 * @param tensor The tensor.
 * @return A rank-0 tensor holding the minimum.
 * @throws std::invalid_argument If @p tensor has no elements.
 */
template <typename dtype> Tensor<dtype> min(const Tensor<dtype>& tensor) {
    if (tensor.numel() == 0) {
        throw std::invalid_argument{"min requires a non-empty tensor"};
    }

    Tensor<dtype> result = Tensor<dtype>::value({}, tensor.data()[0]);
    size_t flat_idx = 0;

    const auto ndim = tensor.ndim();
    const auto shape = tensor.shape();
    const auto stride = tensor.strides();

    size_t src_offset = 0;
    boost::container::small_vector<size_t, 4> idx(ndim, 0);
    for (size_t count = tensor.numel(); count > 0; --count) {
        if (tensor.data()[src_offset] < result.data()[0]) {
            result.data()[0] = tensor.data()[src_offset];
            flat_idx = tensor.numel() - count;
        }

        for (size_t dim = ndim; dim-- > 0;) {
            ++idx[dim];
            src_offset += stride[dim];
            if (idx[dim] < shape[dim]) {
                break;
            }
            idx[dim] = 0;
            src_offset -= stride[dim] * shape[dim];
        }
    }

    vjp::min(tensor, flat_idx, result);
    return result;
}

namespace detail {

template <typename dtype> Tensor<dtype> max(const Tensor<dtype>& a, const Tensor<dtype>& b) {
    return a + relu(b - a);
}

template <typename dtype> Tensor<dtype> min(const Tensor<dtype>& a, const Tensor<dtype>& b) {
    return a - relu(a - b);
}

} // namespace detail

template <typename dtype> Tensor<dtype> max(const Tensor<dtype>& tensor, size_t dim) {
    if (dim >= tensor.ndim()) {
        throw std::out_of_range{"max axis is out of range"};
    }
    auto out = tensor.slice(dim, 0, 1, 1);

    for (size_t i = 1; i < tensor.shape()[dim]; ++i) {
        out = detail::max(out, tensor.slice(dim, i, i + 1, 1));
    }
    return out.squeeze(dim);
}

template <typename dtype> Tensor<dtype> min(const Tensor<dtype>& tensor, size_t dim) {
    if (dim >= tensor.ndim()) {
        throw std::out_of_range{"min axis is out of range"};
    }
    auto out = tensor.slice(dim, 0, 1, 1);

    for (size_t i = 1; i < tensor.shape()[dim]; ++i) {
        out = detail::min(out, tensor.slice(dim, i, i + 1, 1));
    }
    return out.squeeze(dim);
}

namespace detail {

template <typename dtype>
Tensor<dtype> fused_softmax_backward(const Tensor<dtype>& grad, const Tensor<dtype>& y,
                                     size_t axis) {
    if (grad.ndim() != y.ndim() ||
        !std::equal(grad.shape().begin(), grad.shape().end(), y.shape().begin())) {
        throw std::invalid_argument{"softmax backward shapes must match"};
    }
    if (axis >= y.ndim()) {
        throw std::out_of_range{"softmax axis is out of range"};
    }

    const size_t axis_size = y.shape()[axis];
    size_t outer = 1;
    for (size_t d = 0; d < axis; ++d) {
        outer *= y.shape()[d];
    }
    size_t inner = 1;
    for (size_t d = axis + 1; d < y.ndim(); ++d) {
        inner *= y.shape()[d];
    }

    auto gc = grad.detach().contiguous();
    auto yc = y.detach().contiguous();
    auto out = Tensor<dtype>::uninitialized(y.shape());
    const dtype* gp = gc.data();
    const dtype* yp = yc.data();
    dtype* op = out.data();

    for (size_t o = 0; o < outer; ++o) {
        for (size_t i = 0; i < inner; ++i) {
            const size_t base = o * axis_size * inner + i;
            const dtype* gr = gp + base;
            const dtype* yr = yp + base;
            dtype dot = dtype{0};
            for (size_t k = 0; k < axis_size; ++k) {
                dot += gr[k * inner] * yr[k * inner];
            }
            dtype* orow = op + base;
            for (size_t k = 0; k < axis_size; ++k) {
                orow[k * inner] = yr[k * inner] * (gr[k * inner] - dot);
            }
        }
    }
    return out;
}

template <typename dtype>
Tensor<dtype> fused_relu_backward(const Tensor<dtype>& grad, const Tensor<dtype>& x) {
    if (grad.ndim() != x.ndim() ||
        !std::equal(grad.shape().begin(), grad.shape().end(), x.shape().begin())) {
        throw std::invalid_argument{"relu backward shapes must match"};
    }

    auto gc = grad.detach().contiguous();
    auto xc = x.detach().contiguous();
    auto out = Tensor<dtype>::uninitialized(x.shape());
    const size_t count = x.numel();
    const dtype* gp = gc.data();
    const dtype* xp = xc.data();
    dtype* op = out.data();
    for (size_t i = 0; i < count; ++i) {
        op[i] = xp[i] > dtype{0} ? gp[i] : dtype{0};
    }
    return out;
}

template <typename dtype>
Tensor<dtype> fused_gelu_backward(const Tensor<dtype>& grad, const Tensor<dtype>& x) {
    if (grad.ndim() != x.ndim() ||
        !std::equal(grad.shape().begin(), grad.shape().end(), x.shape().begin())) {
        throw std::invalid_argument{"gelu backward shapes must match"};
    }

    auto gc = grad.detach().contiguous();
    auto xc = x.detach().contiguous();
    auto out = Tensor<dtype>::uninitialized(x.shape());
    const size_t count = x.numel();
    const dtype scale = static_cast<dtype>(0.79788456080286541589);
    const dtype coeff = static_cast<dtype>(0.044715);
    const dtype* gp = gc.data();
    const dtype* xp = xc.data();
    dtype* op = out.data();
    for (size_t i = 0; i < count; ++i) {
        const dtype v = xp[i];
        const dtype v2 = v * v;
        const dtype u = scale * (v + coeff * v2 * v);
        const dtype t = std::tanh(u);
        const dtype derivative =
            dtype{0.5} * (dtype{1} + t) +
            dtype{0.5} * v * (dtype{1} - t * t) * scale *
                (dtype{1} + dtype{3} * coeff * v2);
        op[i] = gp[i] * derivative;
    }
    return out;
}

template <typename dtype>
void add_bias_inplace(Tensor<dtype>& out, const Tensor<dtype>& bias) {
    if (!out.is_contiguous()) {
        out = out.contiguous();
    }
    const size_t D = out.shape().back();
    if (bias.numel() == D) {
        auto bc = bias.detach().contiguous();
        const size_t rows = out.numel() / D;
        const dtype* bp = bc.data();
        dtype* op = out.data();
        for (size_t r = 0; r < rows; ++r) {
            dtype* row = op + r * D;
            for (size_t i = 0; i < D; ++i) {
                row[i] += bp[i];
            }
        }
        return;
    }
    out += bias;
}

template <typename dtype>
std::tuple<Tensor<dtype>, Tensor<dtype>, Tensor<dtype>>
fused_layer_norm_backward(const Tensor<dtype>& grad, const Tensor<dtype>& x,
                          const Tensor<dtype>& weight, const Tensor<dtype>& bias, dtype eps) {
    if (x.ndim() == 0) {
        throw std::invalid_argument{"layer_norm requires at least one dimension"};
    }
    const size_t D = x.shape()[x.ndim() - 1];
    if (D == 0 || weight.ndim() != 1 || weight.shape()[0] != D || bias.ndim() != 1 ||
        bias.shape()[0] != D) {
        throw std::invalid_argument{"layer_norm shape mismatch"};
    }
    if (grad.ndim() != x.ndim() ||
        !std::equal(grad.shape().begin(), grad.shape().end(), x.shape().begin())) {
        throw std::invalid_argument{"layer_norm backward shapes must match"};
    }

    auto gc = grad.detach().contiguous();
    auto xc = x.detach().contiguous();
    auto wc = weight.detach().contiguous();
    auto out_dx = Tensor<dtype>::uninitialized(x.shape());
    auto out_dw = Tensor<dtype>::zeros(weight.shape());
    auto out_db = Tensor<dtype>::zeros(bias.shape());

    const size_t rows = x.numel() / D;
    const dtype* gp = gc.data();
    const dtype* xp = xc.data();
    const dtype* wp = wc.data();
    dtype* dxp = out_dx.data();
    dtype* dwp = out_dw.data();
    dtype* dbp = out_db.data();

    for (size_t r = 0; r < rows; ++r) {
        const dtype* xr = xp + r * D;
        const dtype* gr = gp + r * D;
        dtype* dxr = dxp + r * D;

        dtype sum = dtype{0};
        for (size_t i = 0; i < D; ++i) {
            sum += xr[i];
        }
        const dtype mean = sum / static_cast<dtype>(D);

        dtype var_sum = dtype{0};
        for (size_t i = 0; i < D; ++i) {
            const dtype centered = xr[i] - mean;
            var_sum += centered * centered;
        }
        const dtype rstd = dtype{1} / std::sqrt(var_sum / static_cast<dtype>(D) + eps);

        dtype sum_dxhat = dtype{0};
        dtype sum_dxhat_xhat = dtype{0};
        for (size_t i = 0; i < D; ++i) {
            const dtype xhat = (xr[i] - mean) * rstd;
            const dtype dy = gr[i];
            const dtype dxhat = dy * wp[i];
            sum_dxhat += dxhat;
            sum_dxhat_xhat += dxhat * xhat;
            dwp[i] += dy * xhat;
            dbp[i] += dy;
        }
        for (size_t i = 0; i < D; ++i) {
            const dtype xhat = (xr[i] - mean) * rstd;
            const dtype dxhat = gr[i] * wp[i];
            dxr[i] = rstd *
                     (dxhat - (sum_dxhat + xhat * sum_dxhat_xhat) / static_cast<dtype>(D));
        }
    }

    return {std::move(out_dx), std::move(out_dw), std::move(out_db)};
}

} // namespace detail

namespace vjp {

template <typename dtype>
void gelu(const Tensor<dtype>& a, Tensor<dtype>& c) {
    if (!a.is_tracked()) {
        return;
    }

    Tensor<dtype> a2 = track(a);
    record(c, [a2](Trace<dtype>* tr, size_t self_id) {
        Tensor<dtype> tmp1 = track(tr->adjoint(self_id));
        Tensor<dtype> tmp2 = track(tr->adjoint(a2));
        if (Trace<dtype>::stack().empty()) {
            auto dx = nanojax::detail::fused_gelu_backward(tmp1, a2);
            accumulate(tr->adjoint(a2), tmp2, dx);
        } else {
            const dtype scale = static_cast<dtype>(0.79788456080286541589);
            const dtype coeff = static_cast<dtype>(0.044715);
            auto x2 = a2 * a2;
            auto u = scale * (a2 + coeff * x2 * a2);
            auto t = tanh(u);
            auto derivative =
                dtype{0.5} * (dtype{1} + t) +
                dtype{0.5} * a2 * (dtype{1} - t * t) * scale *
                    (dtype{1} + dtype{3} * coeff * x2);
            accumulate(tr->adjoint(a2), tmp2, tmp1 * derivative);
        }
    });
}

template <typename dtype>
void layer_norm(const Tensor<dtype>& x, const Tensor<dtype>& weight, const Tensor<dtype>& bias,
                Tensor<dtype>& out, dtype eps) {
    if (!x.is_tracked() && !weight.is_tracked() && !bias.is_tracked()) {
        return;
    }

    Tensor<dtype> x2 = track(x);
    Tensor<dtype> w2 = track(weight);
    Tensor<dtype> b2 = track(bias);
    record(out, [x2, w2, b2, eps](Trace<dtype>* tr, size_t self_id) {
        Tensor<dtype> tmp1 = track(tr->adjoint(self_id));
        Tensor<dtype> tmp_x = track(tr->adjoint(x2));
        Tensor<dtype> tmp_w = track(tr->adjoint(w2));
        Tensor<dtype> tmp_b = track(tr->adjoint(b2));

        if (Trace<dtype>::stack().empty()) {
            auto [dx, dw, db] =
                nanojax::detail::fused_layer_norm_backward(tmp1, x2, w2, b2, eps);
            accumulate(tr->adjoint(x2), tmp_x, dx);
            accumulate(tr->adjoint(w2), tmp_w, dw);
            accumulate(tr->adjoint(b2), tmp_b, db);
        } else {
            const size_t last = x2.ndim() - 1;
            auto mu = nanojax::mean(x2, last).unsqueeze(last);
            auto diff = x2 - mu;
            auto var = nanojax::mean(diff * diff, last).unsqueeze(last);
            auto inv = dtype{1} / nanojax::sqrt(var + eps);
            auto xhat = diff * inv;

            auto d_xhat = tmp1 * w2;
            auto sum_dxhat = nanojax::sum(d_xhat, last).unsqueeze(last);
            auto sum_dxhat_xhat = nanojax::sum(d_xhat * xhat, last).unsqueeze(last);
            auto dx = inv *
                      (d_xhat - (sum_dxhat + xhat * sum_dxhat_xhat) /
                                    static_cast<dtype>(x2.shape()[last]));
            auto dw = detail::unbroadcast(tmp1 * xhat, w2.shape());
            auto db = detail::unbroadcast(tmp1, b2.shape());

            accumulate(tr->adjoint(x2), tmp_x, dx);
            accumulate(tr->adjoint(w2), tmp_w, dw);
            accumulate(tr->adjoint(b2), tmp_b, db);
        }
    });
}

template <typename dtype>
void softmax(const Tensor<dtype>& x, Tensor<dtype>& out, size_t axis) {
    if (!x.is_tracked()) {
        return;
    }

    Tensor<dtype> x2 = track(x);
    for (Trace<dtype>* t : Trace<dtype>::stack()) {
        t->attach(out);
    }
    Tensor<dtype> y = out;
    record(out, [x2, y, axis](Trace<dtype>* tr, size_t self_id) {
        Tensor<dtype> tmp1 = track(tr->adjoint(self_id));
        Tensor<dtype> tmp2 = track(tr->adjoint(x2));
        if (Trace<dtype>::stack().empty()) {
            auto dx = nanojax::detail::fused_softmax_backward(tmp1, y, axis);
            accumulate(tr->adjoint(x2), tmp2, dx);
        } else {
            auto dot = nanojax::sum(tmp1 * y, axis).unsqueeze(axis);
            auto dx = y * (tmp1 - dot);
            accumulate(tr->adjoint(x2), tmp2, dx);
        }
    });
}

template <typename dtype>
void addmm(const Tensor<dtype>& bias, const Tensor<dtype>& x, const Tensor<dtype>& weight,
           Tensor<dtype>& out) {
    if (!bias.is_tracked() && !x.is_tracked() && !weight.is_tracked()) {
        return;
    }

    Tensor<dtype> b2 = track(bias);
    Tensor<dtype> x2 = track(x);
    Tensor<dtype> w2 = track(weight);
    record(out, [b2, x2, w2](Trace<dtype>* tr, size_t self_id) {
        Tensor<dtype> tmp1 = track(tr->adjoint(self_id));
        Tensor<dtype> tmp_b = track(tr->adjoint(b2));
        Tensor<dtype> tmp_x = track(tr->adjoint(x2));
        Tensor<dtype> tmp_w = track(tr->adjoint(w2));

        if (Trace<dtype>::stack().empty()) {
            auto gb = detail::unbroadcast(tmp1, b2.shape());
            auto gx = nanojax::detail::matmul_transposed(tmp1, w2, false, true);
            auto gw = detail::unbatch(
                nanojax::detail::matmul_transposed(x2, tmp1, true, false), w2.shape());
            accumulate(tr->adjoint(b2), tmp_b, gb);
            accumulate(tr->adjoint(x2), tmp_x, gx);
            accumulate(tr->adjoint(w2), tmp_w, gw);
        } else {
            auto gb = detail::unbroadcast(tmp1, b2.shape());
            auto gx = nanojax::matmul(tmp1, detail::transpose_last_two(w2));
            auto gw = detail::unbatch(
                nanojax::matmul(detail::transpose_last_two(x2), tmp1), w2.shape());
            accumulate(tr->adjoint(b2), tmp_b, gb);
            accumulate(tr->adjoint(x2), tmp_x, gx);
            accumulate(tr->adjoint(w2), tmp_w, gw);
        }
    });
}

} // namespace vjp

template <typename dtype>
Tensor<dtype> addmm(const Tensor<dtype>& bias, const Tensor<dtype>& x,
                    const Tensor<dtype>& weight) {
    if (x.ndim() < 2 || weight.ndim() != 2) {
        return nanojax::matmul(x, weight) + bias;
    }

    auto out = nanojax::detail::matmul_transposed(x, weight, false, false);
    nanojax::detail::add_bias_inplace(out, bias);
    vjp::addmm(bias, x, weight, out);
    return out;
}

template <typename dtype> Tensor<dtype> softmax(const Tensor<dtype>& x, size_t axis) {
    if (axis >= x.ndim()) {
        throw std::out_of_range{"softmax axis is out of range"};
    }
    const size_t axis_size = x.shape()[axis];
    if (axis_size == 0) {
        throw std::invalid_argument{"softmax requires a non-empty axis"};
    }

    size_t outer = 1;
    for (size_t d = 0; d < axis; ++d) {
        outer *= x.shape()[d];
    }
    size_t inner = 1;
    for (size_t d = axis + 1; d < x.ndim(); ++d) {
        inner *= x.shape()[d];
    }

    auto xc = x.detach().contiguous();
    auto out = Tensor<dtype>::uninitialized(x.shape());
    const dtype* xp = xc.data();
    dtype* op = out.data();
    for (size_t o = 0; o < outer; ++o) {
        for (size_t i = 0; i < inner; ++i) {
            const size_t base = o * axis_size * inner + i;
            const dtype* xr = xp + base;
            dtype* orow = op + base;
            dtype maximum = xr[0];
            for (size_t k = 1; k < axis_size; ++k) {
                maximum = std::max(maximum, xr[k * inner]);
            }
            dtype sum = dtype{0};
            for (size_t k = 0; k < axis_size; ++k) {
                const dtype e = std::exp(xr[k * inner] - maximum);
                orow[k * inner] = e;
                sum += e;
            }
            const dtype inv = dtype{1} / sum;
            for (size_t k = 0; k < axis_size; ++k) {
                orow[k * inner] *= inv;
            }
        }
    }

    vjp::softmax(x, out, axis);
    return out;
}

template <typename dtype> Tensor<dtype> gelu(const Tensor<dtype>& tensor) {
    const dtype scale = static_cast<dtype>(0.79788456080286541589);
    const dtype coeff = static_cast<dtype>(0.044715);
    auto result = tensor.map([scale, coeff](dtype v) {
        const dtype v2 = v * v;
        const dtype u = scale * (v + coeff * v2 * v);
        return dtype{0.5} * v * (dtype{1} + std::tanh(u));
    });
    vjp::gelu(tensor, result);
    return result;
}

template <typename dtype>
Tensor<dtype> layer_norm(const Tensor<dtype>& x, const Tensor<dtype>& weight,
                         const Tensor<dtype>& bias, dtype eps) {
    if (x.ndim() == 0) {
        throw std::invalid_argument{"layer_norm requires at least one dimension"};
    }
    const size_t D = x.shape()[x.ndim() - 1];
    if (D == 0 || weight.ndim() != 1 || weight.shape()[0] != D || bias.ndim() != 1 ||
        bias.shape()[0] != D) {
        throw std::invalid_argument{"layer_norm shape mismatch"};
    }

    auto xc = x.detach().contiguous();
    auto wc = weight.detach().contiguous();
    auto bc = bias.detach().contiguous();
    auto out = Tensor<dtype>::uninitialized(x.shape());

    const size_t rows = x.numel() / D;
    const dtype* xp = xc.data();
    const dtype* wp = wc.data();
    const dtype* bp = bc.data();
    dtype* op = out.data();
    for (size_t r = 0; r < rows; ++r) {
        const dtype* xr = xp + r * D;
        dtype* orow = op + r * D;
        dtype sum = dtype{0};
        for (size_t i = 0; i < D; ++i) {
            sum += xr[i];
        }
        const dtype mean = sum / static_cast<dtype>(D);
        dtype var_sum = dtype{0};
        for (size_t i = 0; i < D; ++i) {
            const dtype centered = xr[i] - mean;
            var_sum += centered * centered;
        }
        const dtype rstd = dtype{1} / std::sqrt(var_sum / static_cast<dtype>(D) + eps);
        for (size_t i = 0; i < D; ++i) {
            orow[i] = ((xr[i] - mean) * rstd) * wp[i] + bp[i];
        }
    }

    vjp::layer_norm(x, weight, bias, out, eps);
    return out;
}

} // namespace nanojax
